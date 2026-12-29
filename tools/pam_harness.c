/* Tiny PAM dry-run harness: pam_harness <service> <user> [password] */
#include <security/pam_appl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct conv_data { const char *password; int used; };

static int conversation(int num_msg, const struct pam_message **msg, struct pam_response **resp, void *appdata_ptr) {
    struct conv_data *cd = (struct conv_data *)appdata_ptr;
    struct pam_response *r = calloc((size_t)num_msg, sizeof(*r));
    if (!r) return PAM_BUF_ERR;
    for (int i = 0; i < num_msg; i++) {
        int style = msg[i]->msg_style;
        if (style == PAM_PROMPT_ECHO_OFF) {
            if (cd && cd->password && !cd->used) {
                r[i].resp = strdup(cd->password);
                cd->used = 1;
            } else {
                /* no password available: abort prompt so pam_unix fails fast */
                for (int j = 0; j < i; j++) free(r[j].resp);
                free(r);
                return PAM_CONV_ERR;
            }
        } else if (style == PAM_PROMPT_ECHO_ON) {
            r[i].resp = strdup("user");
        } else {
            if (msg[i]->msg) printf("[pam:%d] %s\n", style, msg[i]->msg);
        }
        r[i].resp_retcode = 0;
    }
    *resp = r;
    return PAM_SUCCESS;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <service> <user> [password]\n", argv[0]);
        return 2;
    }
    struct conv_data cd = { argc >= 4 ? argv[3] : NULL, 0 };
    struct pam_conv conv = { conversation, &cd };
    pam_handle_t *pamh = NULL;
    int rc = pam_start(argv[1], argv[2], &conv, &pamh);
    if (rc != PAM_SUCCESS) { fprintf(stderr, "pam_start: %d\n", rc); return 2; }
    rc = pam_authenticate(pamh, 0);
    printf("pam_authenticate(%s, %s) => %d (%s)\n", argv[1], argv[2], rc,
           pam_strerror(pamh, rc));
    pam_end(pamh, rc);
    return rc == PAM_SUCCESS ? 0 : 1;
}
