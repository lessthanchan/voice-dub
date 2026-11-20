"""List the user's running programs by memory and quit them (graceful SIGTERM only)."""
import os, signal, collections, psutil

# Never offered for quitting: system UI, this app's own process tree, terminals/agents that host it.
PROTECTED = {"kernel_task", "launchd", "WindowServer", "Finder", "Dock", "loginwindow", "SystemUIServer",
             "Terminal", "iTerm2", "claude", "node", "Claude", "Buzz", "buzz"}


def _me():
    return {os.getpid(), *(p.pid for p in psutil.Process().parents())}


def _group(p):
    """Program name: the enclosing .app bundle if any (so 'OrbStack Helper' groups under 'OrbStack')."""
    try:
        for part in (p.exe() or "").split("/"):
            if part.endswith(".app"):
                return part[:-4]
    except psutil.Error:
        pass
    return p.info["name"]


def listing(top=15):
    """-> rows [name, MB, n_procs, pids]; one row per program name, biggest first."""
    mine, uid, g = _me(), os.getuid(), collections.defaultdict(lambda: [0, []])
    for p in psutil.process_iter(["pid", "name", "memory_info", "uids"]):
        i = p.info
        if not i["memory_info"] or not i["uids"] or i["uids"].real != uid or i["pid"] in mine:
            continue
        k = _group(p)
        g[k][0] += i["memory_info"].rss
        g[k][1].append(i["pid"])
    rows = [[n, round(v[0] / 2**20), len(v[1]), ",".join(map(str, v[1]))] for n, v in g.items()]
    return sorted(rows, key=lambda r: -r[1])[:top]


def quit_programs(names):
    """SIGTERM every process of the chosen program names. Returns a human-readable report."""
    mine, uid, done, skipped = _me(), os.getuid(), [], []
    for p in psutil.process_iter(["pid", "name", "uids"]):
        n = _group(p)
        if n not in names:
            continue
        if n in PROTECTED or p.info["pid"] in mine or p.info["uids"].real != uid:
            skipped.append(n); continue
        try:
            p.send_signal(signal.SIGTERM); done.append(n)
        except psutil.Error:
            skipped.append(n)
    return f"종료 요청: {len(done)}개 프로세스 ({', '.join(sorted(set(done))) or '-'})" + \
           (f" / 건너뜀(보호·권한): {', '.join(sorted(set(skipped)))}" if skipped else "")


if __name__ == "__main__":
    assert listing() and listing()[0][1] >= listing()[-1][1]
    assert "건너뜀" in quit_programs({"launchd"})  # protected → never signalled
    print(listing(5))
