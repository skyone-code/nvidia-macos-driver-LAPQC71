/* nvmtl_user_profile.h - user-defined per-application driver settings.
   The user's own block of nvrm610.conf ("my settings, kept on update") can name one application and set any driver knob
   for that process without changing the system-wide value. One line sets one knob:

     NVMTL_APP_BUNDLE_<bundle-id>__<KNOB>=<value>
     NVMTL_APP_EXE_<executable>__<KNOB>=<value>

   A bundle selector matches its exact identifier or a child identifier (`com.example.game` matches
   `com.example.game.steam`, not `com.example.gamehelper`); an executable selector matches getprogname() exactly. When
   several selectors match one knob, an exact bundle wins over an executable, which wins over a bundle prefix; among
   prefixes the longest wins, and a tie goes to the later line, like every other setting in the file.

   Precedence: a knob this process set itself (kept with NVMTL_PROCESS_ENV=1) stays; otherwise a user profile overrides
   both the user's global block and a shipped built-in profile. NVMTL_APP_PROFILE=0 turns all profiles off.

   This file is pure over its inputs (apart from setenv in the apply helper), so tools/test_user_profile.c proves the
   parser, matching and precedence without loading the plugin. */
#ifndef NVMTL_USER_PROFILE_H
#define NVMTL_USER_PROFILE_H
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NVMTL_USER_PROFILE_MAX 128
#define NVMTL_USER_SELECTOR_MAX 160
#define NVMTL_USER_KEY_MAX 80
#define NVMTL_USER_VALUE_MAX 161

typedef struct {
    char kind;                               /* 'b' = bundle id/prefix, 'e' = executable name */
    char selector[NVMTL_USER_SELECTOR_MAX];
    char key[NVMTL_USER_KEY_MAX];
    char value[NVMTL_USER_VALUE_MAX];
} nvmtl_user_profile_entry;

static inline int nvmtl_user_profile_char(int c, int selector)
{
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_') return 1;
    return selector && (c == '.' || c == '-');
}

static inline int nvmtl_user_profile_value_ok(const char *v)
{
    size_t n = 0;
    if (!v || !*v) return 0;
    for (const char *p = v; *p; p++, n++) {
        if (n >= NVMTL_USER_VALUE_MAX - 1) return 0;
        const char c = *p;
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')
              || c == '_' || c == '.' || c == ',' || c == '=' || c == '*' || c == '-')) return 0;
    }
    return 1;
}

static inline int nvmtl_user_profile_key_ok(const char *k)
{
    if (!k || !*k) return 0;
    if (strncmp(k, "NVMTL_", 6) && strncmp(k, "NVK_", 4) && strncmp(k, "NVRM_", 5)) return 0;
    /* Control keys that would change how this file is read or how child processes inherit it are not profile knobs. */
    if (!strcmp(k, "NVMTL_APP_PROFILE") || !strcmp(k, "NVMTL_PROCESS_ENV") || !strcmp(k, "NVMTL_CONF_SET")) return 0;
    for (const char *p = k; *p; p++) if (!nvmtl_user_profile_char((unsigned char)*p, 0)) return 0;
    return 1;
}

/* Parse one key/value from the user block. Returns 1 on a valid profile entry; 0 leaves out untouched. */
static inline int nvmtl_user_profile_parse(const char *key, const char *val, nvmtl_user_profile_entry *out)
{
    if (!key || !val || !out) return 0;
    const char *sel, *sep;
    char kind;
    if (!strncmp(key, "NVMTL_APP_BUNDLE_", 17)) { kind = 'b'; sel = key + 17; }
    else if (!strncmp(key, "NVMTL_APP_EXE_", 14)) { kind = 'e'; sel = key + 14; }
    else return 0;
    sep = strstr(sel, "__");
    if (!sep || sep == sel) return 0;
    size_t sn = (size_t)(sep - sel);
    if (sn >= NVMTL_USER_SELECTOR_MAX || sn == 0) return 0;
    if (sel[0] == '.' || sel[sn - 1] == '.') return 0;
    for (size_t i = 0; i < sn; i++) if (!nvmtl_user_profile_char((unsigned char)sel[i], 1)) return 0;
    const char *knob = sep + 2;
    if (!nvmtl_user_profile_key_ok(knob)) return 0;
    size_t kn = strlen(knob);
    if (kn >= NVMTL_USER_KEY_MAX) return 0;
    if (!nvmtl_user_profile_value_ok(val)) return 0;
    nvmtl_user_profile_entry e;
    memset(&e, 0, sizeof e);
    e.kind = kind;
    memcpy(e.selector, sel, sn); e.selector[sn] = 0;
    memcpy(e.key, knob, kn); e.key[kn] = 0;
    strcpy(e.value, val);
    *out = e;
    return 1;
}

/* How well this entry matches the process, or -1 when it does not. Higher is more specific. */
static inline int nvmtl_user_profile_score(const nvmtl_user_profile_entry *e, const char *exe, const char *bid)
{
    if (!e || !e->selector[0]) return -1;
    if (e->kind == 'e') {
        if (!exe || !*exe || strcmp(exe, e->selector)) return -1;
        return 2000;
    }
    if (!bid || !*bid) return -1;
    if (!strcmp(bid, e->selector)) return 3000 + (int)strlen(e->selector);
    const size_t n = strlen(e->selector);
    if (!strncmp(bid, e->selector, n) && bid[n] == '.') return 1000 + (int)n;
    return -1;
}

/* The winning value for `key` among entries matching (exe, bid), or 0 when none matches. */
static inline int nvmtl_user_profile_lookup(const nvmtl_user_profile_entry *entries, unsigned n,
                                            const char *exe, const char *bid, const char *key,
                                            char *out, size_t cap)
{
    int best = -1;
    const nvmtl_user_profile_entry *win = NULL;
    for (unsigned i = 0; i < n; i++) {
        const nvmtl_user_profile_entry *e = &entries[i];
        if (strcmp(e->key, key)) continue;
        const int score = nvmtl_user_profile_score(e, exe, bid);
        if (score >= 0 && score >= best) { best = score; win = e; }   /* a tie goes to the later line */
    }
    if (!win || !cap || strlen(win->value) >= cap) return 0;
    strcpy(out, win->value);
    return 1;
}

/* Apply every knob from the winning matching entries. user_set(key, ctx) true means the process set that knob itself;
   it is left alone. Appended "KEY=VALUE" pairs go into rec like the built-in profile's, so children forget them. */
static inline unsigned nvmtl_user_profile_apply(const nvmtl_user_profile_entry *entries, unsigned n,
                                                const char *exe, const char *bid,
                                                int (*user_set)(const char *key, void *ctx), void *ctx,
                                                char *rec, size_t recsz, unsigned *kept)
{
    unsigned set = 0, k = 0;
    size_t rn = rec ? strlen(rec) : 0;
    for (unsigned i = 0; i < n; i++) {
        const nvmtl_user_profile_entry *e = &entries[i];
        if (nvmtl_user_profile_score(e, exe, bid) < 0) continue;
        int earlier = 0;
        for (unsigned j = 0; j < i; j++)
            if (!strcmp(entries[j].key, e->key) && nvmtl_user_profile_score(&entries[j], exe, bid) >= 0) { earlier = 1; break; }
        if (earlier) continue;   /* lookup below already picked this knob's winner */
        if (user_set && user_set(e->key, ctx)) { k++; continue; }
        char val[NVMTL_USER_VALUE_MAX];
        if (!nvmtl_user_profile_lookup(entries, n, exe, bid, e->key, val, sizeof val)) continue;
        if (setenv(e->key, val, 1)) continue;
        set++;
        if (rec && recsz > rn + 1) {
            const size_t want = strlen(e->key) + strlen(val) + 2;
            if (rn + want < recsz) {
                if (rn) rec[rn++] = ';';
                rn += (size_t)snprintf(rec + rn, recsz - rn, "%s=%s", e->key, val);
            }
        }
    }
    if (kept) *kept = k;
    return set;
}

#endif