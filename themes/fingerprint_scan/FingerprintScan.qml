// UNIV SECURITY — Print Scan animated fingerprint theme (design asset)
// Target: KDE Plasma 6.8+ lock-screen Fingerprint authenticator / UNIV SECURITY app overlay.
import QtQuick 2.15

Item {
    id: root
    width: 280; height: 320
    property string state: "idle"
    property color accent: state === "success" ? "#34d399"
                         : state === "error"   ? "#f87171"
                         : state === "scanning" ? "#ffc45c"
                         : "#fbbf24"
    property real pos: -1.1
    property real phase: 0

    Timer {
        interval: 33; repeat: true; running: true
        onTriggered: {
            root.phase += 0.05
            if (root.state === "scanning") {
                root.pos += 0.05
                if (root.pos > 1.1) root.pos = -1.1
            } else root.pos = -1.1
            canvas.requestPaint()
        }
    }

    Rectangle {
        anchors.fill: parent; radius: 18
        gradient: Gradient {
            GradientStop { position: 0.0; color: "#160f06" }
            GradientStop { position: 1.0; color: "#080a14" }
        }
        border.color: "#1e2d4d"; border.width: 1
    }

    Canvas {
        id: canvas
        anchors.fill: parent; anchors.margins: 8
        onPaint: {
            var ctx = getContext("2d")
            ctx.clearRect(0, 0, width, height)
            var cx = width / 2, cy = height / 2 - 10
            var base = root.accent
            function rgba(a) { return "rgba(" + Math.round(base.r * 255) + "," + Math.round(base.g * 255) + "," + Math.round(base.b * 255) + "," + a + ")" }

            ctx.save()
            // oval sensor clip
            ctx.beginPath()
            ctx.ellipse(cx - width * 0.30, cy - height * 0.34, width * 0.60, height * 0.68)
            ctx.clip()

            // concentric ridges
            for (var i = 0; i < 26; i++) {
                var rx = width * 0.045 + i * width * 0.022
                var ry = height * 0.06 + i * height * 0.026
                ctx.strokeStyle = rgba(0.36)
                ctx.lineWidth = 1.5
                ctx.beginPath()
                ctx.ellipse(cx - rx, cy - ry + Math.sin(i * 0.6) * 4, rx * 2, ry * 2)
                ctx.stroke()
            }
            // core whorl
            ctx.strokeStyle = rgba(0.65); ctx.lineWidth = 2
            ctx.beginPath(); ctx.ellipse(cx - width * 0.055, cy - height * 0.075, width * 0.11, height * 0.15); ctx.stroke()
            ctx.beginPath(); ctx.ellipse(cx - width * 0.085, cy - height * 0.115, width * 0.17, height * 0.23); ctx.stroke()

            // sweeping scan line
            if (root.state === "scanning") {
                var y = cy + root.pos * height * 0.38
                var g = ctx.createLinearGradient(0, y - 28, 0, y)
                g.addColorStop(0.0, rgba(0))
                g.addColorStop(1.0, rgba(0.28))
                ctx.fillStyle = g
                ctx.fillRect(cx - width * 0.34, y - 28, width * 0.68, 28)
                ctx.strokeStyle = "rgba(255,255,255,0.9)"; ctx.lineWidth = 2
                ctx.beginPath(); ctx.moveTo(cx - width * 0.34, y); ctx.lineTo(cx + width * 0.34, y); ctx.stroke()
            }
            ctx.restore()
        }
    }

    Text {
        anchors.horizontalCenter: parent.horizontalCenter
        anchors.bottom: parent.bottom; anchors.bottomMargin: 16
        color: "#e6f1ff"; font.bold: true; font.pixelSize: 13
        text: root.state === "scanning" ? "TOUCH THE SENSOR…"
            : root.state === "success" ? "FINGERPRINT MATCHED"
            : root.state === "error" ? "SCAN FAILED" : "PRINT SCAN · STANDBY"
    }
}
