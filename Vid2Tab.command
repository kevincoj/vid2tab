#!/bin/bash
# Double-click to start Vid2Tab: the web app opens in your browser. Keep this window open while you use it;
# close it (or press Ctrl+C) to stop Vid2Tab. Your sheets are kept in the "sheets" folder next to this file.
# "Update" in the app closes Vid2Tab, updates it in this window, and starts it again here.

# All in a function, read whole before it runs: an update replaces this file while it runs.
main() {
    cd "$(dirname "$0")" || exit 1

    if [ ! -x .venv/bin/python ]; then
        echo "First start: setting Vid2Tab up ..."
        ./install.sh || { echo; echo "Setup failed (see above). Press Return to close."; read -r; exit 1; }
    fi

    # This folder's Vid2Tab already running (another window)? Just open it. Another copy of Vid2Tab doesn't count.
    if [ $# = 0 ] && port=$(running_port); then
        echo "Vid2Tab is already running: opening http://127.0.0.1:$port/"
        open "http://127.0.0.1:$port/"
        exit 0
    fi

    export VID2TAB_LAUNCHER=1    # tells the app it can ask this window to update it (exit code 75)
    .venv/bin/python -m tabvid.web "$@"
    status=$?
    if [ $status = 75 ]; then
        update_here
        # Start the new Vid2Tab.command (the page is already open in the browser).
        rest=()
        for arg in "$@"; do [ "$arg" = --no-open ] || rest+=("$arg"); done
        echo; echo "Starting Vid2Tab again ..."
        exec ./Vid2Tab.command ${rest[@]+"${rest[@]}"} --no-open
    fi
    if [ $status != 0 ]; then
        echo; echo "Vid2Tab stopped with an error (see above). Press Return to close."; read -r
    fi
    exit $status
}

running_port() {   # the port this folder's Vid2Tab answers on (/api/hello's root_id: other copies don't count)
    local id port
    id=$(printf '%s' "$(pwd -P)" | shasum -a 1 | cut -c1-12)
    for port in $(seq 8765 8784); do
        curl -s --max-time 1 "http://127.0.0.1:$port/api/hello" 2>/dev/null | grep -q "\"root_id\": \"$id\"" \
            && { echo "$port"; return 0; }
    done
    return 1
}

# The update the app asked for: git (update.sh) here, or the zip updater for a copy without .git. The result goes
# to .vid2tab-update.json for the page to show (the zip updater writes its own; update.sh's is written here).
update_here() {
    echo; echo "Updating Vid2Tab (your sheets are not touched) ..."
    if [ ! -d .git ]; then
        .venv/bin/python -m tabvid.update ${VID2TAB_UPDATE_ZIP:+--zip "$VID2TAB_UPDATE_ZIP"}
        return
    fi
    local before after code
    before=$(git rev-parse HEAD 2>/dev/null)
    ./update.sh 2>&1 | tee .vid2tab-update.log
    code=${PIPESTATUS[0]}
    after=$(git rev-parse HEAD 2>/dev/null)
    if [ "$code" = 0 ] && [ "$before" = "$after" ]; then state=up_to_date
    elif [ "$code" = 0 ]; then state=updated
    elif [ "$before" = "$after" ]; then state=failed_unchanged
    else state=run_update_again
    fi
    # Standard library only: this runs even if the new code is broken. Only an update the app started (a result
    # in state "running") is reported.
    .venv/bin/python - "$state" <<'EOF' || true
import json, os, sys, time
state, path, log = sys.argv[1], '.vid2tab-update.json', '.vid2tab-update.log'
try:
    with open(path, encoding='utf-8') as file:
        result = json.load(file)
except (OSError, ValueError):
    sys.exit(0)
if not isinstance(result, dict) or result.get('state') != 'running':
    sys.exit(0)
result.update(state=state, finished=time.time())
if state == 'updated':
    try:
        with open('VERSION', encoding='utf-8') as file:
            result['to'] = file.read().split()[0]
    except (OSError, IndexError):
        pass
if state in ('failed_unchanged', 'run_update_again'):
    try:
        with open(log, encoding='utf-8', errors='replace') as file:
            lines = [line.strip() for line in file if line.strip()]
    except OSError:
        lines = []
    result['error'] = lines[-1] if lines else 'The update did not finish.'
    result['log'] = os.path.abspath(log)
with open(path + '.tmp', 'w', encoding='utf-8', newline='\n') as file:
    file.write(json.dumps(result, ensure_ascii=False) + '\n')
    file.flush()
    os.fsync(file.fileno())
os.replace(path + '.tmp', path)
EOF
}

main "$@"
exit
