/*
 * pam_lumenid.so — UNIV SECURITY Facial Scan PAM module.
 *
 * Thin, dependency-light client: it sends one JSON request to the root
 * univ-security daemon over a Unix socket and turns the reply into a PAM
 * decision + message. It never touches the camera or models itself.
 *
 * Return-code rules (designed to be lockout-safe):
 *   - KDE noninteractive biometric slots ("kde-*"): PAM_AUTH_ERR on a judged
 *     failure so the slot stays armed; PAM_AUTHINFO_UNAVAIL only when the
 *     daemon/camera is unavailable (slot retired for this lock).
 *   - Password-bearing services (e.g. kde): always PAM_AUTHINFO_UNAVAIL on
 *     any failure so the next module runs and pam_faillock never counts a
 *     face attempt.  Boot login (plasmalogin) intentionally does NOT run
 *     biometrics before pam_unix: that blocks the password conversation until
 *     every biometric prompt times out, so typed passwords get lost.
 */
#define _GNU_SOURCE
#include <security/pam_modules.h>
#include <security/pam_ext.h>
#include <syslog.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <signal.h>
#include <poll.h>
#include <unistd.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pwd.h>

#define DEFAULT_SOCKET "/run/univ-security/daemon.sock"
#define DEFAULT_TIMEOUT_MS 2800
#define KDE_SLOT_TIMEOUT_MS 11000
#define MAX_REPLY 4096

static void json_escape(const char *in, char *out, size_t outsz) {
    size_t j = 0;
    if (!in) in = "";
    for (size_t i = 0; in[i] && j + 2 < outsz; i++) {
        unsigned char c = (unsigned char)in[i];
        if (c == '"' || c == '\\') {
            if (j + 2 >= outsz) break;
            out[j++] = '\\'; out[j++] = (char)c;
        } else if (c == '\n' || c == '\r' || c == '\t') {
            out[j++] = ' ';
        } else if (c >= 0x20 && c < 0x7f) {
            out[j++] = (char)c;
        }
    }
    out[j] = '\0';
}

/* Extract a simple top-level string field value from a flat JSON object. */
static int json_get_string(const char *json, const char *key, char *out, size_t outsz) {
    char pat[96];
    snprintf(pat, sizeof(pat), "\"%s\":\"", key);
    const char *p = strstr(json, pat);
    if (!p) return 0;
    p += strlen(pat);
    size_t j = 0;
    while (*p && *p != '"' && j + 1 < outsz) {
        char c = *p++;
        if (c == '\\' && *p) {
            c = *p++;
            if (c == 'n') c = '\n';
            else if (c == 't') c = '\t';
        }
        out[j++] = c;
    }
    out[j] = '\0';
    return 1;
}

static int json_get_bool(const char *json, const char *key) {
    char pat[96];
    snprintf(pat, sizeof(pat), "\"%s\":true", key);
    return strstr(json, pat) != NULL;
}

static int write_all(int fd, const char *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, buf + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        off += (size_t)n;
    }
    return 0;
}

PAM_EXTERN int pam_sm_authenticate(pam_handle_t *pamh, int flags, int argc, const char **argv) {
    const char *sock_path = DEFAULT_SOCKET;
    int timeout_ms = -1;
    (void)flags;
    for (int i = 0; i < argc; i++) {
        if (strncmp(argv[i], "socket=", 7) == 0) sock_path = argv[i] + 7;
        else if (strncmp(argv[i], "timeout_ms=", 11) == 0) {
            int v = atoi(argv[i] + 11);
            if (v >= 300 && v <= 10000) timeout_ms = v;
        }
    }

    const char *user = NULL;
    if (pam_get_user(pamh, &user, NULL) != PAM_SUCCESS || !user || !*user) {
        return PAM_AUTHINFO_UNAVAIL;
    }
    const void *service_item = NULL;
    pam_get_item(pamh, PAM_SERVICE, &service_item);
    const char *service = service_item ? (const char *)service_item : "unknown";
    pid_t light_pid = -1;
    if (timeout_ms < 0) {
        /* KDE noninteractive biometric slots keep retrying internally across the lock. */
        timeout_ms = (strncmp(service, "kde-", 4) == 0) ? KDE_SLOT_TIMEOUT_MS : DEFAULT_TIMEOUT_MS;
    }

    /* Emergency kill switch: return unavailable silently so biometrics vanish
       and the password prompt proceeds normally. No password/PAM stack change. */
    if (access("/run/univ-security.disabled", F_OK) == 0 ||
        access("/run/univ-security/disabled", F_OK) == 0 ||
        access("/var/lib/univ-security/EMERGENCY_OFF", F_OK) == 0) {
        pam_syslog(pamh, LOG_INFO, "pam_lumenid: emergency-off marker present; skipping biometrics");
        return PAM_AUTHINFO_UNAVAIL;
    }

    /* Single non-error status message: the KDE lock screen shows this above
       the password field (and does not play the reject/failure animation).
       Never use pam_error for an in-progress status. */
    pam_info(pamh, "Facial Scan is scanning…");

    /* Illuminate the lock screen with a white border light so the face is
       visible even in a dark room.  Runs in the user's graphical session
       (not as root, so it can connect to their Wayland/X11 display). */
    {
        struct passwd *pw = getpwnam(user);
        uid_t target_uid = pw ? pw->pw_uid : (uid_t)-1;
        gid_t target_gid = pw ? pw->pw_gid : (gid_t)-1;
        char runtime_dir[64];
        snprintf(runtime_dir, sizeof(runtime_dir), "/run/user/%u",
                 target_uid != (uid_t)-1 ? (unsigned int)target_uid : 0u);

        light_pid = fork();
        if (light_pid == 0) {
            /* Child: switch to the target user so the overlay can connect
               to their Wayland/X11 session. */
            if (target_uid != (uid_t)-1) {
                setgid(target_gid);
                setuid(target_uid);
            }
            setenv("XDG_RUNTIME_DIR", runtime_dir, 1);
            setenv("XDG_CURRENT_DESKTOP", "KDE", 1);
            setenv("DISPLAY", ":0", 1);
            setenv("WAYLAND_DISPLAY", "wayland-0", 1);
            execl("/usr/local/bin/univ-security-lockscreen-light",
                  "univ-security-lockscreen-light", "on", (char *)NULL);
            _exit(127);
        }
    }

    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) {
        pam_syslog(pamh, LOG_WARNING, "pam_lumenid: socket() failed: %s", strerror(errno));
        pam_error(pamh, "Facial Scan unavailable. Enter your password.");
        if (light_pid > 0) { kill(light_pid, SIGTERM); waitpid(light_pid, NULL, WNOHANG); }
        return PAM_AUTHINFO_UNAVAIL;
    }
    struct timeval tv;
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (strlen(sock_path) >= sizeof(addr.sun_path)) {
        close(fd);
        return PAM_AUTHINFO_UNAVAIL;
    }
    strncpy(addr.sun_path, sock_path, sizeof(addr.sun_path) - 1);

    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        pam_syslog(pamh, LOG_WARNING, "pam_lumenid: cannot connect %s: %s", sock_path, strerror(errno));
        pam_error(pamh, "Facial Scan service is not running. Enter your password.");
        close(fd);
        if (light_pid > 0) { kill(light_pid, SIGTERM); waitpid(light_pid, NULL, WNOHANG); }
        return PAM_AUTHINFO_UNAVAIL;
    }

    char eu[256], es[128], req[1024];
    json_escape(user, eu, sizeof(eu));
    json_escape(service, es, sizeof(es));
    int reqlen = snprintf(req, sizeof(req),
                          "{\"cmd\":\"authenticate\",\"user\":\"%s\",\"service\":\"%s\",\"timeout_ms\":%d}\n",
                          eu, es, timeout_ms);
    if (reqlen <= 0 || (size_t)reqlen >= sizeof(req) || write_all(fd, req, (size_t)reqlen) != 0) {
        pam_syslog(pamh, LOG_WARNING, "pam_lumenid: write failed: %s", strerror(errno));
        pam_error(pamh, "Facial Scan unavailable. Enter your password.");
        close(fd);
        if (light_pid > 0) { kill(light_pid, SIGTERM); waitpid(light_pid, NULL, WNOHANG); }
        return PAM_AUTHINFO_UNAVAIL;
    }

    char reply[MAX_REPLY];
    size_t total = 0;
    while (total + 1 < sizeof(reply)) {
        ssize_t n = read(fd, reply + total, sizeof(reply) - 1 - total);
        if (n > 0) {
            total += (size_t)n;
            if (memchr(reply, '\n', total)) break;
        } else if (n == 0) {
            break;
        } else {
            if (errno == EINTR) continue;
            break;
        }
    }
    close(fd);
    reply[total] = '\0';
    if (total == 0) {
        pam_syslog(pamh, LOG_WARNING, "pam_lumenid: empty/timeout daemon reply");
        pam_error(pamh, "Facial Scan timed out. Enter your password.");
        if (light_pid > 0) { kill(light_pid, SIGTERM); waitpid(light_pid, NULL, WNOHANG); }
        /* Keep the KDE biometric slot armed instead of retiring it for this lock. */
        return strncmp(service, "kde-", 4) == 0 ? PAM_AUTH_ERR : PAM_AUTHINFO_UNAVAIL;
    }

    int ok = json_get_bool(reply, "ok");
    char status[64] = "unknown", msg[512] = "";
    json_get_string(reply, "status", status, sizeof(status));
    if (!json_get_string(reply, "message", msg, sizeof(msg)) || !msg[0]) {
        snprintf(msg, sizeof(msg), "Facial Scan failed. Enter your password.");
    }

    int is_kde_bio = (strncmp(service, "kde-", 4) == 0);
    if (ok) {
        pam_syslog(pamh, LOG_INFO, "pam_lumenid: verified user=%s service=%s", user, service);
        if (light_pid > 0) { kill(light_pid, SIGTERM); waitpid(light_pid, NULL, WNOHANG); }
        return PAM_SUCCESS;
    }

    pam_syslog(pamh, LOG_INFO, "pam_lumenid: failed user=%s service=%s status=%s", user, service, status);
    pam_error(pamh, "%s", msg);

    int unavailable = (strcmp(status, "not_enrolled") == 0 ||
                       strcmp(status, "disabled") == 0 ||
                       strcmp(status, "camera_error") == 0 ||
                       strcmp(status, "internal_error") == 0 ||
                       strcmp(status, "no_response") == 0 ||
                       strcmp(status, "forbidden") == 0 ||
                       strcmp(status, "bad_request") == 0);
    if (unavailable) {
        if (light_pid > 0) { kill(light_pid, SIGTERM); waitpid(light_pid, NULL, WNOHANG); }
        return PAM_AUTHINFO_UNAVAIL;
    }
    if (is_kde_bio) {
        if (light_pid > 0) { kill(light_pid, SIGTERM); waitpid(light_pid, NULL, WNOHANG); }
        return PAM_AUTH_ERR;       /* keep biometric slot armed */
    }
    if (light_pid > 0) { kill(light_pid, SIGTERM); waitpid(light_pid, NULL, WNOHANG); }
    return PAM_AUTHINFO_UNAVAIL;               /* let password/fingerprint run */
}

PAM_EXTERN int pam_sm_setcred(pam_handle_t *pamh, int flags, int argc, const char **argv) {
    (void)pamh; (void)flags; (void)argc; (void)argv;
    return PAM_SUCCESS;
}

PAM_EXTERN int pam_sm_acct_mgmt(pam_handle_t *pamh, int flags, int argc, const char **argv) {
    (void)pamh; (void)flags; (void)argc; (void)argv;
    return PAM_SUCCESS;
}
