// SPDX-License-Identifier: MIT
// UNIV SECURITY — System Settings KCM page (Plasma 6).
#include <kcmodule.h>
#include <KPluginFactory>
#include <QDir>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QMessageBox>
#include <QProcess>
#include <QPushButton>
#include <QStandardPaths>
#include <QTimer>
#include <QVBoxLayout>
#include <QWidget>

namespace {
QString capture(const QString &program, const QStringList &args, int timeoutMs = 8000)
{
    QProcess p;
    p.start(program, args);
    if (!p.waitForStarted(3000)) {
        return {};
    }
    if (!p.waitForFinished(timeoutMs)) {
        p.kill();
        return {};
    }
    return QString::fromUtf8(p.readAllStandardOutput() + p.readAllStandardError()).trimmed();
}

QString currentUser()
{
    return QString::fromUtf8(qgetenv("USER"));
}

void launchWizard(const QString &kind)
{
    QProcess::startDetached(QStringLiteral("/usr/local/bin/univ-security"),
                            {QStringLiteral("gui"), QStringLiteral("--wizard"), kind});
}
}

class UnivSecurityKcm : public KCModule
{
    Q_OBJECT
public:
    explicit UnivSecurityKcm(QObject *parent, const KPluginMetaData &data)
        : KCModule(parent, data)
    {
        buildUi();
        refresh();
        // The capture wizard runs as a detached process; poll so this page updates as
        // soon as a face/fingerprint enrollment finishes (no manual Refresh needed).
        auto *poll = new QTimer(this);
        connect(poll, &QTimer::timeout, this, &UnivSecurityKcm::refresh);
        poll->start(2000);
    }

    void refresh()
    {
        const QString user = currentUser();
        // Facial Scan status (daemon must be running)
        const QString face = capture(QStringLiteral("/usr/local/bin/univ-security"),
                                     {QStringLiteral("face-status"), QStringLiteral("--user"), user}, 2500);
        m_faceStatus->setText(face.isEmpty()
                                  ? QStringLiteral("Facial Scan daemon is not running. Start univ-security.service.")
                                  : face);
        const bool faceEnrolled = !face.isEmpty() && face.contains(QStringLiteral("enrolled"))
                                  && !face.contains(QStringLiteral("not enrolled"));
        if (m_faceDelete) {
            m_faceDelete->setVisible(faceEnrolled);
            m_faceDelete->setEnabled(faceEnrolled);
        }
        if (m_faceSetup) {
            m_faceSetup->setText(faceEnrolled ? QStringLiteral("Re-enroll Facial Scan…")
                                              : QStringLiteral("Set Up Facial Scan…"));
        }
        // Print Scan status
        const QString fp = capture(QStringLiteral("fprintd-list"), {user}, 2000);
        if (fp.isEmpty()) {
            m_fpStatus->setText(QStringLiteral("fprintd is not installed or not running."));
        } else if (fp.contains(QStringLiteral("no fingers enrolled"), Qt::CaseInsensitive)) {
            m_fpStatus->setText(QStringLiteral("Print Scan: no fingerprint enrolled yet."));
            if (m_fpButton) m_fpButton->setText(QStringLiteral("Enroll Fingerprint…"));
        } else {
            QStringList fingers;
            const QStringList lines = fp.split(QLatin1Char('\n'));
            for (const QString &line : lines) {
                if (line.trimmed().startsWith(QStringLiteral("- #"))) {
                    fingers << line.trimmed().mid(2);
                }
            }
            m_fpStatus->setText(fingers.isEmpty()
                                    ? QStringLiteral("Print Scan: ready")
                                    : QStringLiteral("Print Scan: %1 fingerprint(s) enrolled — %2").arg(fingers.size()).arg(fingers.join(QStringLiteral(", "))));
            if (m_fpButton) m_fpButton->setText(QStringLiteral("Manage Fingerprints…"));
        }
    }

private:
    QLabel *m_faceStatus = nullptr;
    QLabel *m_fpStatus = nullptr;
    QPushButton *m_fpButton = nullptr;
    QPushButton *m_faceSetup = nullptr;
    QPushButton *m_faceDelete = nullptr;

    void buildUi()
    {
        QWidget *w = widget();
        auto *root = new QVBoxLayout(w);
        root->setContentsMargins(24, 20, 24, 20);
        root->setSpacing(14);

        auto *title = new QLabel(QStringLiteral("<span style='font-size:20px;font-weight:800;'>UNIV SECURITY — Biometric Login</span>"));
        title->setTextFormat(Qt::RichText);
        root->addWidget(title);
        auto *sub = new QLabel(QStringLiteral("Facial Scan and Print Scan are optional on-device biometrics. Your password always works and is never changed here."));
        sub->setWordWrap(true);
        root->addWidget(sub);

        // ---- Facial Scan -------------------------------------------------
        auto *faceBox = new QGroupBox(QStringLiteral("Facial Scan"));
        auto *fv = new QVBoxLayout(faceBox);
        m_faceStatus = new QLabel();
        m_faceStatus->setWordWrap(true);
        fv->addWidget(m_faceStatus);
        auto *frow = new QHBoxLayout();
        m_faceSetup = new QPushButton(QStringLiteral("Set Up Facial Scan…"));
        m_faceDelete = new QPushButton(QStringLiteral("Remove Facial Scan…"));
        m_faceDelete->setVisible(false);
        m_faceDelete->setEnabled(false);
        frow->addWidget(m_faceSetup);
        frow->addWidget(m_faceDelete);
        frow->addStretch(1);
        fv->addLayout(frow);
        auto *faceHint = new QLabel(QStringLiteral("One face per account. Opens a live preview wizard with a real-time 468-point 3D face mesh, distance guidance, background blur and a brief (~0.7 s) screen colour/dot light stage. Lighting/occlusion variants are built live; captures are never stored as photos — only numeric templates and an AES-256-GCM encrypted mesh/texture packet."));
        faceHint->setWordWrap(true);
        fv->addWidget(faceHint);
        root->addWidget(faceBox);

        connect(m_faceSetup, &QPushButton::clicked, this, [] { launchWizard(QStringLiteral("face")); });
        connect(m_faceDelete, &QPushButton::clicked, this, [this] {
            const QString user = currentUser();
            if (QMessageBox::question(widget(), QStringLiteral("Remove Facial Scan"),
                                      QStringLiteral("Remove all Facial Scan templates for %1?").arg(user))
                != QMessageBox::StandardButton::Yes) {
                return;
            }
            capture(QStringLiteral("/usr/local/bin/univ-security"),
                    {QStringLiteral("delete"), QStringLiteral("--user"), user, QStringLiteral("--yes")}, 5000);
            refresh();
        });

        // ---- Print Scan --------------------------------------------------
        auto *fpBox = new QGroupBox(QStringLiteral("Print Scan"));
        auto *prow = new QVBoxLayout(fpBox);
        m_fpStatus = new QLabel();
        m_fpStatus->setWordWrap(true);
        prow->addWidget(m_fpStatus);
        auto *pbuttons = new QHBoxLayout();
        m_fpButton = new QPushButton(QStringLiteral("Enroll Fingerprint…"));
        pbuttons->addWidget(m_fpButton);
        pbuttons->addStretch(1);
        prow->addLayout(pbuttons);
        auto *fpHint = new QLabel(QStringLiteral("Opens the Print Scan manager: see every enrolled finger, remove one, or add another (all 10 fingers supported). Your desktop may ask for your password once (polkit) to authorize enrollment."));
        fpHint->setWordWrap(true);
        prow->addWidget(fpHint);
        root->addWidget(fpBox);
        connect(m_fpButton, &QPushButton::clicked, this, [] { launchWizard(QStringLiteral("fingerprint")); });

        // ---- Password / Users -------------------------------------------
        auto *pwBox = new QGroupBox(QStringLiteral("Login Password & Users"));
        auto *wrow = new QVBoxLayout(pwBox);
        auto *pwHint = new QLabel(QStringLiteral("To change your login password, manage users, or view/delete fingerprints with KDE's native controls, open the Users settings page."));
        pwHint->setWordWrap(true);
        wrow->addWidget(pwHint);
        auto *pwBtn = new QPushButton(QStringLiteral("Open Users & Password Settings…"));
        wrow->addWidget(pwBtn, 0, Qt::AlignLeft);
        root->addWidget(pwBox);
        connect(pwBtn, &QPushButton::clicked, this, [] {
            QProcess::startDetached(QStringLiteral("systemsettings"), {QStringLiteral("kcm_users")});
        });

        auto *refreshBtn = new QPushButton(QStringLiteral("Refresh status"));
        root->addWidget(refreshBtn, 0, Qt::AlignLeft);
        connect(refreshBtn, &QPushButton::clicked, this, &UnivSecurityKcm::refresh);

        auto *note = new QLabel(QStringLiteral("Passwords stay in charge: Facial Scan auto-runs in the lock-screen biometric slot on Plasma 6.7.5 and Print Scan uses KDE's native fingerprint option; both fall back to your password. Emergency password-only mode: run `sudo univ-security emergency-off` in a terminal (re-enable with emergency-on; password/sudo/polkit are never changed). With a 720p RGB webcam there is no IR/depth — this is a convenience unlock, not Face ID-grade spoof resistance."));
        note->setWordWrap(true);
        root->addWidget(note);
        root->addStretch(1);
    }
};

K_PLUGIN_CLASS_WITH_JSON(UnivSecurityKcm, "kcm_univsecurity.json")

#include "kcm_univsecurity.moc"
