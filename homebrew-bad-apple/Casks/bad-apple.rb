cask "bad-apple" do
  version "1.1.0"
  # Update this sha256 for each release. package_minimal_release.sh prints the final hash.
  sha256 "526b3691dae58f06781f54f3c122ce9361e82999fa078f7087773ac08b55dae4"

  url "https://github.com/savageAZfck/bad-apple-releases/releases/download/v#{version}/Bad_Apple-#{version}-unsigned.zip"
  name "Bad Apple"
  desc "Sovereign, local AI operating-system layer"
  homepage "https://github.com/savageAZfck/bad-apple-releases"

  # The release zip contains both the .app bundle and the bad_apple platform.
  # Homebrew copies the app to /Applications; postflight copies the platform
  # to ~/.bad_apple/versions and runs the native platform installer.
  depends_on :macos
  depends_on arch: :arm64

  app "Bad_Apple-#{version}-unsigned/Bad Apple.app"

  postflight_steps do
    # Keep a pristine, persistent copy of the platform per version so the
    # LaunchDaemons and menu bar app continue to work after Homebrew cleans
    # up the staged download. Create the versioned state root first: on a
    # cold install ~/.bad_apple does not exist yet and the copy fails.
    run "/bin/mkdir",
        args: ["-p", "#{Dir.home}/.bad_apple/versions/{{version}}"],
        must_succeed: true

    copy "Bad_Apple-{{version}}-unsigned",
         ".bad_apple/versions/{{version}}/Bad_Apple-{{version}}-unsigned",
         source_base: :staged_path,
         target_base: :home,
         recursive:   true,
         overwrite:   true

    run ".bad_apple/versions/{{version}}/Bad_Apple-{{version}}-unsigned/install.sh",
        base:           :home,
        sudo:           true,
        print_stdout:   true,
        print_stderr:   true,
        must_succeed:   true,
        writable_paths: ["{{appdir}}/Bad Apple.app"],
        writable_base:  :home
  end

  uninstall_preflight_steps do
    run "/bin/launchctl",
        args: ["bootout", "system/com.badapple.supervisor"],
        sudo: true, must_succeed: false
    run "/bin/launchctl",
        args: ["bootout", "system/com.badapple.mlx"],
        sudo: true, must_succeed: false
    run "/bin/launchctl",
        args: ["bootout", "system/com.badapple.gatekeeper"],
        sudo: true, must_succeed: false
    run "/bin/rm",
        args: ["-f", "/usr/local/bin/badapple", "/usr/local/bin/badapple-fetch"],
        sudo: true, must_succeed: false
    # User LaunchAgents live in the console user's gui domain; boot them out
    # and remove the plists so no agent keeps pointing at a deleted payload.
    ["com.badapple.tts", "com.badapple.menubar", "com.badapple.dashboard",
     "com.badapple.checkpoint", "com.badapple.identity_agent"].each do |label|
      run "/bin/launchctl",
          args: ["bootout", "gui/#{Process.uid}/#{label}"],
          must_succeed: false
      run "/bin/rm",
          args: ["-f", "#{Dir.home}/Library/LaunchAgents/#{label}.plist"],
          must_succeed: false
    end
  end

  zap trash: [
    "/var/lib/bad_apple",
    "/var/log/bad_apple*.log",
    "~/.bad_apple",
  ]

  caveats <<~EOS
    Bad Apple is an unsigned, air-gapped app. Homebrew removes the Gatekeeper
    quarantine flag during install, but if you see a warning, run:
      xattr -dr com.apple.quarantine "/Applications/Bad Apple.app"

    The system daemons, Piper neural voice runtime, and all Tri-Brain
    weights are installed during this cask. The three brains are:
      Brain 1: shipped 4B ANE manifest on the Neural Engine (reflex route; configurable)
      Brain 2: Qwen3-8B-4bit on the GPU (everyday reasoning; shipped/code default)
      Brain 3: Qwen3-14B-4bit (full GPU on <=16 GB; split GPU + Neural Engine above 16 GB; escalation)
    The installer downloads the split weight parts from this release and
    verifies their SHA-256 checksums. No first-use model download is needed.
  EOS
end
