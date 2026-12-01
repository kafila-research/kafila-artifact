# Kafila desktop app

The Kafila app for macOS and Windows. It runs a model on this machine or
across several, in a session other machines join with a code.

The app keeps to itself, so it installs beside Ollama without either
disturbing the other:

| | macOS | Windows |
| --- | --- | --- |
| App | `/Applications/Kafila.app` | `%LOCALAPPDATA%\Programs\Kafila` |
| Data (database, sessions, models) | `~/Library/Application Support/Kafila` | `%LOCALAPPDATA%\Kafila` |
| Logs | `~/Library/Logs/Kafila` | `%LOCALAPPDATA%\Kafila\logs` |

- **Model server.** The app's model server, `kafila`, listens on
  `127.0.0.1:11535`, not Ollama's port.
- **Models.** Models are stored in the data directory unless Settings says
  otherwise.
- **Moving the data.** `KAFILA_DATA_DIR` moves the data and logs, which is
  useful for development.

## Development

### Desktop app

Build the model server first. The app looks for it in `dist/<os>/`, then on
`PATH`.

```bash
go generate ./app/... &&
go run ./app/cmd/app
```

`KAFILA_DEBUG=1` turns on debug logging.

### UI development

Install the tool that generates the UI's TypeScript types from Go:

```bash
go install github.com/tkrajina/typescriptify-golang-structs/tscriptify@latest
```

Start the React development server, which hot-reloads:

```bash
cd app/ui/app
npm install
npm run dev
```

In a separate terminal, run the app with `-dev`:

```bash
go generate ./app/... &&
KAFILA_DEBUG=1 go run ./app/cmd/app -dev
```

The `-dev` flag:

- loads the UI from the Vite dev server at http://localhost:5173;
- serves the UI's API on the fixed port http://127.0.0.1:3001;
- sends CORS headers for cross-origin requests.

## Build

The build stamps two values into the app:

- the version, from `git describe`, or from `VERSION` if it is set;
- the default rendezvous, from `KAFILA_RENDEZVOUS`, or
  `34.129.114.53:19400` if that is not set, the rendezvous in Melbourne
  (Google Cloud, australia-southeast2, a static address). Users can change it in
  Settings.

### macOS

```sh
./scripts/build_darwin.sh
```

This builds the model server and `dist/Kafila.app`, then always builds
`dist/Kafila.dmg`.

Without `APPLE_IDENTITY` the app and disk image are unsigned, and macOS
quarantines them. When `APPLE_IDENTITY` is set, the build also signs,
notarizes and staples both, using `APPLE_ID`, `APPLE_PASSWORD` and
`APPLE_TEAM_ID`.

`./scripts/build_darwin.sh app` rebuilds only the app and the disk image from
an earlier build.

### Windows

The installer is built with [Inno Setup](https://jrsoftware.org/isinfo.php).

```powershell
.\scripts\build_windows.ps1
```

This builds the model server with its runtime, including MLX's CUDA
libraries, then the app, then `dist\KafilaSetup.exe`.

- **Files.** The installer puts `Kafila App.exe` and `kafila.exe` in the app
  directory, and adds that directory to the user's `PATH`.
- **Links.** It registers the `kafila://` scheme for session links.
- **Signing.** Executables and the installer are signed only when
  `KEY_CONTAINER` is set.
- **Uninstalling.** This removes the app and its data, and keeps downloaded
  models unless the user asks for them to go too.

The app's icon and version details come from `app/winres/winres.json`, which
the build turns into a resource object with
[go-winres](https://github.com/tc-hib/go-winres).

### Icons

The icons are generated from the caravan strip and committed:

```sh
python3 scripts/brand/make_icons.py
```

This needs Pillow, and `iconutil` on macOS.
