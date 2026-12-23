/* test_user_profile.c - user-defined per-application settings (plugin/nvmtl_user_profile.h).
   Build and run anywhere: cc -I plugin tools/test_user_profile.c -o /tmp/test_user_profile && /tmp/test_user_profile */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include "nvmtl_user_profile.h"

static int fails;
static void arm(const char *what, int ok) { printf("%s  %s\n", ok ? "ok  " : "FAIL", what); if (!ok) fails++; }
static int user_says(const char *key, void *ctx) { return !strcmp(key, (const char *)ctx); }

int main(void)
{
    nvmtl_user_profile_entry e[16], out;
    unsigned n = 0;

    arm("a bundle selector and one knob parse",
        nvmtl_user_profile_parse("NVMTL_APP_BUNDLE_com.example.game__NVK_LOCAL_MAP_SYSMEM", "0", &e[n++])
        && e[n - 1].kind == 'b' && !strcmp(e[n - 1].selector, "com.example.game")
        && !strcmp(e[n - 1].key, "NVK_LOCAL_MAP_SYSMEM") && !strcmp(e[n - 1].value, "0"));
    arm("an executable selector parses",
        nvmtl_user_profile_parse("NVMTL_APP_EXE_Blender__NVMTL_METALFX_NATIVE_PROFILE", "1", &e[n++])
        && e[n - 1].kind == 'e' && !strcmp(e[n - 1].selector, "Blender"));
    arm("a per-application frame-limit list is a valid value",
        nvmtl_user_profile_parse("NVMTL_APP_EXE_Game__NVMTL_FPS_LIMIT", "Game=60,*=0", &out));
    arm("malformed lines are refused: no separator, empty selector, bad selector char, path, empty knob, meta knob, a shell character",
        !nvmtl_user_profile_parse("NVMTL_APP_BUNDLE_com.example.game", "1", &out)
        && !nvmtl_user_profile_parse("NVMTL_APP_BUNDLE___NVK_X", "1", &out)
        && !nvmtl_user_profile_parse("NVMTL_APP_BUNDLE_com/ex__NVK_X", "1", &out)
        && !nvmtl_user_profile_parse("NVMTL_APP_BUNDLE_com.example/a__NVK_X", "1", &out)
        && !nvmtl_user_profile_parse("NVMTL_APP_BUNDLE_com.example__", "1", &out)
        && !nvmtl_user_profile_parse("NVMTL_APP_BUNDLE_com.example__FOO_BAR", "1", &out)
        && !nvmtl_user_profile_parse("NVMTL_APP_BUNDLE_com.example__NVMTL_PROCESS_ENV", "1", &out)
        && !nvmtl_user_profile_parse("NVMTL_APP_BUNDLE_com.example__NVK_X", "1;rm", &out)
        && !nvmtl_user_profile_parse("NVMTL_APP_BUNDLE_.hidden__NVK_X", "1", &out)
        && !nvmtl_user_profile_parse("NVMTL_APP_BUNDLE_com.example__NVK_X", "", &out));
    arm("a value with a space, slash or newline is refused (an update would drop it anyway)",
        !nvmtl_user_profile_parse("NVMTL_APP_BUNDLE_com.example__NVK_A", "a b", &out)
        && !nvmtl_user_profile_parse("NVMTL_APP_BUNDLE_com.example__NVK_A", "/tmp/x", &out)
        && !nvmtl_user_profile_parse("NVMTL_APP_BUNDLE_com.example__NVK_A", "1\n", &out));

    arm("a bundle selector matches its exact id and a child id",
        nvmtl_user_profile_score(&e[0], "Game", "com.example.game") > 0
        && nvmtl_user_profile_score(&e[0], "Game", "com.example.game.steam") > 0);
    arm("but not another app whose id merely starts with the same letters",
        nvmtl_user_profile_score(&e[0], "Game", "com.example.gamehelper") < 0);
    arm("an executable selector matches the name exactly, not another case or a helper",
        nvmtl_user_profile_score(&e[1], "Blender", "com.example.other") > 0
        && nvmtl_user_profile_score(&e[1], "blender", "com.example.other") < 0
        && nvmtl_user_profile_score(&e[1], "BlenderHelper", "com.example.other") < 0);

    /* specificity: exact bundle > executable > bundle prefix; longer prefix > shorter; later line wins a tie */
    n = 0;
    nvmtl_user_profile_parse("NVMTL_APP_BUNDLE_com.example__NVK_LOCAL_MAP_SYSMEM", "1", &e[n++]);
    nvmtl_user_profile_parse("NVMTL_APP_BUNDLE_com.example.game__NVK_LOCAL_MAP_SYSMEM", "2", &e[n++]);
    nvmtl_user_profile_parse("NVMTL_APP_BUNDLE_com.example.game.steam__NVK_LOCAL_MAP_SYSMEM", "3", &e[n++]);
    nvmtl_user_profile_parse("NVMTL_APP_EXE_Game__NVK_LOCAL_MAP_SYSMEM", "4", &e[n++]);
    char v[NVMTL_USER_VALUE_MAX];
    arm("longest matching bundle prefix wins over shorter ones and over the executable",
        nvmtl_user_profile_lookup(e, n, "Game", "com.example.game.steam", "NVK_LOCAL_MAP_SYSMEM", v, sizeof v) && !strcmp(v, "3"));
    arm("an exact bundle id wins over an executable selector",
        nvmtl_user_profile_lookup(e, n, "Game", "com.example.game", "NVK_LOCAL_MAP_SYSMEM", v, sizeof v) && !strcmp(v, "2"));
    arm("with only a broad prefix and the executable left, the executable wins",
        nvmtl_user_profile_lookup(e + 0, 1, "Game", "com.example.game", "NVK_LOCAL_MAP_SYSMEM", v, sizeof v)
        && nvmtl_user_profile_lookup(e + 3, 1, "Game", "com.example.game", "NVK_LOCAL_MAP_SYSMEM", v, sizeof v) && !strcmp(v, "4"));
    nvmtl_user_profile_parse("NVMTL_APP_BUNDLE_com.example.game__NVK_LOCAL_MAP_SYSMEM", "5", &e[n++]);
    arm("a tie between two matching selectors goes to the later line",
        nvmtl_user_profile_lookup(e, n, "Game", "com.example.game", "NVK_LOCAL_MAP_SYSMEM", v, sizeof v) && !strcmp(v, "5"));

    /* apply: winning knobs set, unrelated keys untouched, a knob the process set itself kept and counted */
    n = 0;
    nvmtl_user_profile_parse("NVMTL_APP_BUNDLE_com.example.game__NVK_LOCAL_MAP_SYSMEM", "0", &e[n++]);
    nvmtl_user_profile_parse("NVMTL_APP_BUNDLE_com.example.game__NVMTL_PRIVATE_POOL", "1", &e[n++]);
    nvmtl_user_profile_parse("NVMTL_APP_BUNDLE_com.example.other__NVMTL_IMAGE_POOL", "1", &e[n++]);
    unsetenv("NVK_LOCAL_MAP_SYSMEM"); unsetenv("NVMTL_PRIVATE_POOL"); unsetenv("NVMTL_IMAGE_POOL"); unsetenv("NVMTL_OTHER");
    setenv("NVMTL_OTHER", "keep", 1);
    char rec[512] = "NVMTL_FROM_CONF=1"; unsigned kept = 9;
    unsigned set = nvmtl_user_profile_apply(e, n, "Game", "com.example.game.steam", NULL, NULL, rec, sizeof rec, &kept);
    arm("a matching profile sets every one of its knobs", set == 2 && getenv("NVK_LOCAL_MAP_SYSMEM") && !strcmp(getenv("NVK_LOCAL_MAP_SYSMEM"), "0")
        && getenv("NVMTL_PRIVATE_POOL") && !strcmp(getenv("NVMTL_PRIVATE_POOL"), "1"));
    arm("another application's profile does not apply, and an unrelated knob stays",
        !getenv("NVMTL_IMAGE_POOL") && !strcmp(getenv("NVMTL_OTHER"), "keep"));
    arm("the applied knobs join the conf record after what was there, so a child forgets them",
        kept == 0 && !strncmp(rec, "NVMTL_FROM_CONF=1;", 18)
        && strstr(rec, "NVK_LOCAL_MAP_SYSMEM=0") && strstr(rec, "NVMTL_PRIVATE_POOL=1"));

    unsetenv("NVK_LOCAL_MAP_SYSMEM"); unsetenv("NVMTL_PRIVATE_POOL");
    setenv("NVK_LOCAL_MAP_SYSMEM", "1", 1);
    rec[0] = 0;
    set = nvmtl_user_profile_apply(e, n, "Game", "com.example.game.steam", user_says, "NVK_LOCAL_MAP_SYSMEM", rec, sizeof rec, &kept);
    arm("a knob the process set itself wins, is counted as kept, and is not written to the record",
        set == 1 && kept == 1 && !strcmp(getenv("NVK_LOCAL_MAP_SYSMEM"), "1")
        && strstr(rec, "NVMTL_PRIVATE_POOL=1") && !strstr(rec, "NVK_LOCAL_MAP_SYSMEM"));

    unsetenv("NVK_LOCAL_MAP_SYSMEM"); unsetenv("NVMTL_PRIVATE_POOL"); unsetenv("NVMTL_OTHER");
    set = nvmtl_user_profile_apply(e, n, "WindowServer", "com.apple.WindowServer", NULL, NULL, NULL, 0, &kept);
    arm("a process no profile matches gets nothing",
        set == 0 && !getenv("NVK_LOCAL_MAP_SYSMEM") && !getenv("NVMTL_PRIVATE_POOL"));

    set = nvmtl_user_profile_apply(e, n, NULL, NULL, NULL, NULL, NULL, 0, &kept);
    arm("a process with no name and no bundle gets nothing", set == 0);

    printf(fails ? "FAIL: %d failed\n" : "PASS all arms\n", fails);
    return fails ? 1 : 0;
}