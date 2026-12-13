#!/bin/bash
# Read the whole installer before doing anything when this is piped into bash.
main() {
    local dir apps parent top app bundle_id launcher_path foreign_app
    local -a unpacked
    dir=${VID2TAB_GET_DIR:-$HOME/Vid2Tab}
    apps=${VID2TAB_GET_APPS:-$HOME/Applications}

    if [ -e "$dir" ] || [ -L "$dir" ]; then
        printf 'Vid2Tab is already installed in %s.\n' "$dir"
        printf 'To start it, open Vid2Tab from Applications. To repair it, run: "%s/install.sh"\n' "$dir"
        exit 1
    fi

    parent=$(dirname "$dir")
    mkdir -p "$parent" || { printf 'Could not create %s (see above). Nothing was installed.\n' "$dir"; exit 1; }
    parent=$(cd "$parent" && pwd -P) || exit 1
    dir=$parent/$(basename "$dir")
    temp=$(mktemp -d "$parent/.vid2tab-get.XXXXXX") || exit 1
    trap 'rm -rf "$temp"' EXIT
    trap 'exit 1' HUP INT TERM

    printf '%s\n' 'Downloading Vid2Tab ...'
    if [ -n "${VID2TAB_GET_ZIP:-}" ]; then
        cp "$VID2TAB_GET_ZIP" "$temp/download.zip"
    else
        curl -fL --progress-bar -o "$temp/download.zip" https://github.com/kevincoj/vid2tab/archive/refs/heads/main.zip
    fi
    if [ $? != 0 ]; then
        printf '%s\n' 'Could not download Vid2Tab (no internet?). Nothing was installed.'
        exit 1
    fi

    mkdir "$temp/unpacked" || exit 1
    if ! unzip -q "$temp/download.zip" -d "$temp/unpacked"; then
        printf '%s\n' 'The download is not a Vid2Tab zip. Nothing was installed.'
        exit 1
    fi
    shopt -s nullglob dotglob
    unpacked=("$temp/unpacked/"*)
    if [ "${#unpacked[@]}" != 1 ] || [ ! -d "${unpacked[0]}" ] || [ -L "${unpacked[0]}" ] \
        || [ ! -f "${unpacked[0]}/Vid2Tab.command" ] || [ ! -f "${unpacked[0]}/install.sh" ]; then
        printf '%s\n' 'The download is not a Vid2Tab zip. Nothing was installed.'
        exit 1
    fi
    top=${unpacked[0]}
    mv "$top" "$dir" || exit 1
    chmod +x "$dir/install.sh" "$dir/update.sh" "$dir/Vid2Tab.command" "$dir/Update Vid2Tab.command" || exit 1

    if [ "${VID2TAB_GET_NO_SETUP:-}" != 1 ]; then
        if ! (cd "$dir" && ./install.sh </dev/null); then
            printf 'Setup did not finish (see above). Run it again with: "%s/install.sh"\n' "$dir"
            exit 1
        fi
    fi

    mkdir -p "$apps" || exit 1
    app=$apps/Vid2Tab.app
    foreign_app=0
    bundle_id=
    if [ -e "$app" ] || [ -L "$app" ]; then
        bundle_id=$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "$app/Contents/Info.plist" 2>/dev/null)
        if [ "$bundle_id" = local.vid2tab.launcher ]; then
            rm -rf "$app" || exit 1
        else
            foreign_app=1
            printf 'Note: %s belongs to another app and was left alone.\n' "$app"
        fi
    fi
    if [ ! -e "$app" ] && [ ! -L "$app" ]; then
        mkdir -p "$app/Contents/MacOS" || exit 1
        cat > "$app/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleExecutable</key><string>Vid2Tab</string>
    <key>CFBundleIdentifier</key><string>local.vid2tab.launcher</string>
    <key>CFBundleName</key><string>Vid2Tab</string>
    <key>CFBundleDisplayName</key><string>Vid2Tab</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>LSMinimumSystemVersion</key><string>10.15</string>
</dict>
</plist>
PLIST
        [ $? = 0 ] || exit 1
        if [ -f "$dir/icons/AppIcon.icns" ]; then
            if ! (
                mkdir -p "$app/Contents/Resources" &&
                cp "$dir/icons/AppIcon.icns" "$app/Contents/Resources/AppIcon.icns" &&
                { [ ! -f "$dir/icons/Assets.car" ] || cp "$dir/icons/Assets.car" "$app/Contents/Resources/Assets.car"; } &&
                /usr/libexec/PlistBuddy -c 'Add :CFBundleIconFile string AppIcon' "$app/Contents/Info.plist" &&
                /usr/libexec/PlistBuddy -c 'Add :CFBundleIconName string AppIcon' "$app/Contents/Info.plist"
            ) 2>/dev/null; then
                printf '%s\n' 'Note: could not add the Vid2Tab icon.'
            fi
        fi
        # Escape the characters that have meaning inside a shell's double quotes.
        launcher_path=${dir//\\/\\\\}
        launcher_path=${launcher_path//\"/\\\"}
        launcher_path=${launcher_path//\$/\\\$}
        launcher_path=${launcher_path//\`/\\\`}
        printf '#!/bin/bash\nopen -a Terminal "%s/Vid2Tab.command"\n' "$launcher_path" > "$app/Contents/MacOS/Vid2Tab" || exit 1
        chmod +x "$app/Contents/MacOS/Vid2Tab" || exit 1
        touch "$app"
    fi

    printf 'Vid2Tab is installed in %s.\n' "$dir"
    if [ "$foreign_app" = 1 ]; then
        printf 'Next time, double-click Vid2Tab.command in %s.\n' "$dir"
    else
        printf '%s\n' 'Next time, open Vid2Tab from Applications (or type Vid2Tab in Spotlight).'
    fi
    if [ "${VID2TAB_GET_NO_START:-}" != 1 ]; then
        printf '%s\n' 'Starting it now in a new Terminal window; you can close this one.'
        if [ "$foreign_app" = 1 ]; then
            open -a Terminal "$dir/Vid2Tab.command"
        else
            open "$app"
        fi
    fi
}

main "$@"
