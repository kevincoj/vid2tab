# Vid2Tab

Vid2Tab turns a guitar TAB video (a YouTube link or a video file on your computer) into a clean PDF sheet you can
print or play from. It reads the TAB the video already shows: no transcribing by ear, no guessing of notes.
The sheet is the video's own TAB, cleaned up, with each page or scroll shown once and laid out for paper and
screen.

Then you can play from it on screen: full screen pages that turn with a key or a Bluetooth page-turner pedal,
and **play along**, the video beside the sheet with the line being played tinted, pages turning by
themselves, click a measure to jump there, and drag across measures to loop them.

Everything runs on your computer (a Mac or a Windows PC). You use it in your web browser, but nothing is uploaded
anywhere.

**Use it for personal practice.** The TAB belongs to the people who made the video: credit them, and support
them (subscribe, buy their TAB books or Patreon sheets) if you learn from their work. You are responsible for
following [YouTube's Terms of Service](https://www.youtube.com/t/terms) when you download a video.

## What you need

- A Mac (Apple silicon or Intel) with macOS 12 or newer, or a PC with Windows 10 (version 1803 or newer) or
  Windows 11. No admin rights are needed.
- An internet connection for the install. You do not need to install Python: the installer fetches its own
  copy (Python 3.13, through [uv](https://docs.astral.sh/uv/)) and keeps it inside the Vid2Tab folder.
- About 700 MB of disk space, plus room for the videos of your sheets.

## Install on a Mac (once)

1. Open **Terminal** (press Cmd+Space, type "Terminal", press Return).
2. Copy this line, paste it into Terminal and press Return:

   ```sh
   curl -fsSL https://raw.githubusercontent.com/kevincoj/vid2tab/main/get.sh | bash
   ```

3. Wait until it says **Vid2Tab is installed**; Vid2Tab then opens in a new window.

Vid2Tab is now in the **Vid2Tab** folder in your home folder (in Finder: Go > Home), and a Vid2Tab app in your
Applications folder. Vid2Tab keeps everything it installs (its Python included) in the Vid2Tab folder.
Running `install.sh` again is safe: it only fixes or adds what is missing.

Developers: `git clone https://github.com/kevincoj/vid2tab.git ~/Vid2Tab && ~/Vid2Tab/install.sh` also works (needs git;
if your Mac asks for the "command line developer tools", click **Install**, wait, then paste the line again);
that copy updates with git.

## Install on Windows (once)

1. Open **PowerShell**: click Start, type PowerShell, press Enter.
2. Paste this line and press Enter:

   ```powershell
   irm https://raw.githubusercontent.com/kevincoj/vid2tab/main/get.ps1 | iex
   ```

3. A second window sets Vid2Tab up (a few minutes) and opens it in your browser.

Vid2Tab is in `C:\Vid2Tab`.

Vid2Tab keeps everything it installs (its Python included) in that folder: nothing is installed elsewhere on your
PC. To remove Vid2Tab, delete the folder (move your **sheets** folder somewhere else first if you want to keep them).

If PowerShell says running scripts is disabled (some work or school PCs):

1. Download Vid2Tab: [github.com/kevincoj/vid2tab/archive/refs/heads/main.zip](https://github.com/kevincoj/vid2tab/archive/refs/heads/main.zip).
2. Right-click the downloaded **vid2tab-main.zip**, choose **Extract All...**, type `C:\` as the place to extract
   to, and click **Extract**. Then rename the new folder `C:\vid2tab-main` to `C:\Vid2Tab`.

   Keep Vid2Tab in a simple place like this: a folder whose path has only letters A-Z (no accents, as in
   "José"), not too long, and not inside OneDrive (Windows often keeps Documents and Desktop in OneDrive).
   Vid2Tab says so if its folder will not work.
3. Open the folder and double-click **Vid2Tab.bat**. The first time, Windows may say **"Windows protected your
   PC"**: click **More info**, then **Run anyway**. A black window opens and sets Vid2Tab up (a few minutes; it
   needs the internet), then Vid2Tab opens in your browser.

## Start

**On Windows:** use the **Vid2Tab** shortcut on the Desktop or in the Start Menu, or double-click **Vid2Tab.bat**
in the Vid2Tab folder. Vid2Tab opens in your browser (at http://127.0.0.1:8765). **Keep the black window open**
while you use Vid2Tab; close it to stop Vid2Tab. Double-clicking it again while it runs just opens the browser page.

**On a Mac:** open **Vid2Tab** from Applications, Spotlight or Launchpad. Drag the app to the Dock to start it with
one click. You can also double-click **Vid2Tab.command** in the Vid2Tab folder. A Terminal window opens and Vid2Tab
opens in your browser (at http://127.0.0.1:8765). **Keep the Terminal window open** while you use Vid2Tab; close it
to stop Vid2Tab. Double-clicking it again while it runs just opens the browser page.

Only for a copy downloaded with a browser, macOS may say it cannot check the file for malicious software.
Then right-click (or Control-click) Vid2Tab.command, choose **Open**, then **Open** again; macOS remembers it after that.

## Update

When a new version is out, Vid2Tab says so at the top of its page: click **Update**. Vid2Tab closes, updates in its
window (keep that window open), starts again, and the page comes back by itself with the result. **Not now** hides
the note until the next version.

You can also update by hand: double-click **Update Vid2Tab.command** (every Mac install) or **Update Vid2Tab.bat** (Windows). It gets the latest Vid2Tab, installs anything new it needs, and
always updates yt-dlp, the part that downloads from YouTube (YouTube changes often, so an update is the first
thing to try when downloads stop working). Your sheets are not touched. On a Mac, if Vid2Tab was running,
close its Terminal window and start it again afterwards. On Windows, the update closes Vid2Tab itself; start it
again afterwards.

On Windows, an update that cannot finish (no internet, a file held by antivirus, the PC switched off halfway)
leaves Vid2Tab as it was: the old version, never a mix. If the PC was switched off during an update, the next start
of Vid2Tab finishes putting the old version back. If Vid2Tab does not start after a failed update, run Update
Vid2Tab.bat again.

## Make a sheet

1. **Paste a YouTube link** on the home screen (or choose a video file on your computer).
2. **Check the details.** Vid2Tab fills in the title and artist from the video; change them if you like.
   The title is printed on page 1 and names the PDF. If the TAB is only in part of the video (say after a
   spoken intro), give a start and end time, so only that part is downloaded.
   **Repeats**: *As played* (the default) prints every page the video shows, in order. *As written* prints a page
   that comes back the same (a repeat, D.C., D.S.) only once, when Vid2Tab can tell for sure.
3. **Choose the music area.** Vid2Tab shows a frame of the video with its guess in green. If the box covers
   the TAB staff (with the chord names and numbers above it), go on; otherwise drag a new box around it.
   Other moments of the video are shown below, so you can check the box fits them all.
4. **Watermarks.** Drag a box over each logo or channel name that sits on the music. It is painted out in every
   frame; music under a see-through logo is recovered. No watermarks? Just go on.
5. **Make the sheet.** This takes from under a minute to a few minutes, depending on the video's length.

The sheet screen shows the pages, a **Download PDF** button and anything worth checking (below). You can
change the title, the music area, the part of the video or the repeats later and make it again; the video is
kept, so this is quick. Sheets are kept in the **sheets** folder inside the Vid2Tab folder.

Sheet music already as a PDF? **Open a PDF** on the home screen to play from it in play mode.

## What the notes on a sheet mean

Vid2Tab always makes a PDF, even when it is unsure about something. Instead of stopping, it lists what is worth
a look, in plain words, with the measure numbers:

- **Things to check** (amber): a spot that may be wrong. For example, a measure much wider or narrower than
  the others (two measures run together, or a barline missed), measure numbers that skip or go back (a page
  of the video may be missing or doubled), or a part of the video that was hard to read. Compare that spot
  with the video; most are fine.
- **Notes** (folded away): small things Vid2Tab did on purpose, such as a page the video showed twice that
  was printed once.
- **Problem** (red): the sheet could not be made, for example because no TAB staff was found in the music
  area. Choose the music area again, or check the start and end time.

**Full report** shows the technical details. To tell me about a wrong sheet, use **Report a problem** (below).

## Play mode

**▶ Play** on a sheet opens it for playing: the pages fit the screen height (two side by side in a wide
window).

- **Turn pages:** Space, the arrow keys, Page Up / Page Down, or a Bluetooth page-turner pedal (they send
  these keys). Clicking the left or right edge of the page also turns.
- **F**: full screen. **Esc**: leave full screen, then back to the sheet.
- **Half turns** (toolbar): the first press brings in the top of the next page while you finish the bottom of
  this one.
- **Colours:** Auto, Light, Dark, or Night (light notes on a dark page).
- Vid2Tab remembers the page you were on.

## Play along

**Play along** in play mode's toolbar shows the video beside the sheet (above it in a tall window).

- **K** plays and pauses (Space keeps turning pages, so a pedal never stops the music). Speed: 0.5x, 0.75x,
  1x or others; slower speeds keep the pitch.
- **Follow** (on by default): the line being played is tinted and the pages turn by themselves. Videos with a
  moving cursor also get a ring around the measure and a playhead. Turning a page yourself pauses following
  until the music gets there (or click Follow).
- **Click a measure** to jump there (one second early, to count in).
- **Drag across measures** to loop them. "Pause between repeats" adds a short break before each repeat; the
  x on the loop's label removes it.
- The video can sit beside the sheet, or be hidden (the sound only) for videos from your computer. Drag the divider
  to resize it.

The video plays in YouTube's own player when it can. If YouTube does not allow embedding (or you are offline),
the copy Vid2Tab kept plays instead.

Timing is good but not perfect: with a cursor in the video it is usually within a third of a second; without
one, about half a second, more on the first and last line.

## "Sign in to confirm you're not a bot"

Sometimes YouTube refuses downloads with this message, more often after many downloads in a short time.
Vid2Tab then says so and points to the fix:

1. Open **Settings** (top right) and turn on **Use my browser's YouTube sign-in for downloads**.
2. Choose the browser you use YouTube in, and make sure you are signed in to YouTube there.
3. Try again.

This is off unless you turn it on. When it is on, the downloader reads that browser's YouTube cookies on your
computer, only while downloading, and sends them only to YouTube. On a Mac, macOS may ask for permission the first
time (Safari may need Terminal to have "Full Disk Access" in System Settings > Privacy & Security; Chrome asks for
your Mac password to unlock its keychain). On Windows, choose **Firefox**: Chrome, Edge and other Chromium
browsers usually cannot share their YouTube sign-in there.

**"YouTube did not offer the video for download"** (in the details: "Requested format is not available") usually
passes too: wait a while and try again. If it keeps happening, run **Update Vid2Tab**, and try with the
browser sign-in turned on (or off, if it is on).

Other download errors: run **Update Vid2Tab** first.

## Privacy

- Vid2Tab runs entirely on your computer. Your videos and sheets stay in the Vid2Tab folder.
- Vid2Tab collects no data: no accounts, no analytics, no tracking.
- It talks to YouTube only to read a video's title, to download a video you asked for, and to show the
  embedded player in play along. The embedded YouTube player is run by Google and covered by
  [Google's Privacy Policy](https://policies.google.com/privacy) (Vid2Tab uses YouTube's privacy-enhanced
  mode). Using YouTube means following [YouTube's Terms of Service](https://www.youtube.com/t/terms).
- The browser sign-in setting above is off unless you turn it on.
- **Report a problem** only saves a file on your computer; you decide whether to send it (see below).
- Once per start it reads one small file from GitHub (raw.githubusercontent.com) naming the newest Vid2Tab, to offer
  an update. Like any web page visit, GitHub sees your IP address; nothing about your sheets is sent. Turn it off in
  **Settings**.

## Report a problem

If a sheet comes out wrong, or something else goes wrong, click **Report a problem**: on the sheet's page (under
"Not quite right?", or in the red box when a sheet could not be made), on the progress screen when a download
fails, or in **Settings** for anything not tied to one sheet (installing, updating, downloads).

Type what went wrong, then **Save .zip**. The file goes to your Downloads folder; nothing is sent automatically.
Send it to the person who shared Vid2Tab with you, or attach it to a new issue at
[github.com/kevincoj/vid2tab/issues](https://github.com/kevincoj/vid2tab/issues) (a free GitHub account is needed). A
screenshot of the wrong spot helps too.

The file holds your note, the Vid2Tab version, your computer's system version and processor, and for a sheet: the
video link and start/end times, the sheet's log, report and notes (and those you marked "Looks fine"), your changes,
the music area and logo boxes, and three small pictures of the music area. Never the video, its sound or your other
sheets; your name is removed from file locations. On a Mac, if you see a folder instead of a .zip (Safari unpacks
it), right-click it, choose **Compress**, and send that.

## For programmers

The pipeline is also a command line tool:

```sh
.venv/bin/python -m tabvid URL_OR_VIDEO -o runs/NAME [--title T] [--artist A] [--start 1:40] [--end 4:24]
.venv/bin/python -m tabvid.web [--port 8765] [--sheets sheets] [--no-open]
```

Tests: `./install.sh --dev`, then `.venv/bin/python -m pytest tabvid/tests -q`. On Windows the Python is
`.venv\Scripts\python.exe`.

## License

[MIT](LICENSE). The fonts in `tabvid/web/fonts/` (Fraunces, Figtree) are under the SIL Open Font License
(the OFL files next to them).
