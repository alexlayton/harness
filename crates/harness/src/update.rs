//! GitHub Releases version checks and self-update support.

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use sha2::Digest;
use std::path::{Path, PathBuf};
use std::process::Command as ProcessCommand;
use std::time::Duration;

const RELEASE_API: &str = "https://api.github.com/repos/alexlayton/harness/releases/latest";
const RELEASES: &str = "https://github.com/alexlayton/harness/releases";

#[derive(Deserialize)]
struct Release {
    tag_name: String,
    assets: Vec<ReleaseAsset>,
}

#[derive(Deserialize)]
struct ReleaseAsset {
    name: String,
    browser_download_url: String,
}

fn is_newer(current: &str, latest: &str) -> bool {
    let Ok(current) = semver::Version::parse(current) else {
        return false;
    };
    let tag = latest.strip_prefix('v').unwrap_or(latest);
    let Ok(latest) = semver::Version::parse(tag) else {
        return false;
    };
    latest.pre.is_empty() && latest > current
}

fn host_target(os: &str, arch: &str) -> Option<&'static str> {
    // These are std::env::consts values, not uname's "Darwin"/"Linux" names.
    match (os, arch) {
        ("linux", "x86_64") => Some("x86_64-unknown-linux-gnu"),
        ("linux", "aarch64") => Some("aarch64-unknown-linux-gnu"),
        ("macos", "aarch64") => Some("aarch64-apple-darwin"),
        ("macos", "x86_64") => Some("x86_64-apple-darwin"),
        _ => None,
    }
}

fn update_notice(current: &str, latest: &str) -> Option<String> {
    is_newer(current, latest)
        .then(|| format!("New version available: {latest} (run `harness update`)"))
}

/// How long a cached release check is trusted before another is attempted.
/// One request per half-day keeps startup off the network without hiding a
/// release for long.
const CHECK_INTERVAL: Duration = Duration::from_secs(12 * 60 * 60);

/// `$HARNESS_STATE_DIR/update-check.json`, else `~/.harness/update-check.json`.
/// Sibling of the models.dev cache and the frecency database, so callers that
/// never create the state directory simply skip the check.
fn cache_path() -> Option<PathBuf> {
    let root = std::env::var_os("HARNESS_STATE_DIR")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .or_else(|| std::env::var_os("USERPROFILE"))
                .filter(|value| !value.is_empty())
                .map(|home| PathBuf::from(home).join(".harness"))
        })?;
    Some(root.join("update-check.json"))
}

/// A previous release check, persisted so startup never waits on GitHub.
#[derive(Debug, PartialEq, Eq, Deserialize, serde::Serialize)]
struct CachedCheck {
    /// Unix seconds at which the API answered.
    checked_at: u64,
    latest_tag: String,
}

fn read_cache(path: &Path) -> Option<CachedCheck> {
    serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()
}

fn cache_is_fresh(cached: &CachedCheck, now: u64) -> bool {
    now.saturating_sub(cached.checked_at) < CHECK_INTERVAL.as_secs()
}

/// Write via a sibling temp file and rename: several `harness` processes can
/// start at once, and a process exiting mid-write must not leave a truncated
/// cache that silently disables update checks until it is deleted.
fn write_cache(path: &Path, cached: &CachedCheck) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("json.{}.tmp", std::process::id()));
    let bytes = serde_json::to_vec(cached).map_err(std::io::Error::other)?;
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}

/// The update notice from the last check, without touching the network.
/// Startup stays offline; [`spawn_refresh`] fills this in for the next launch.
pub(crate) fn cached_notice() -> Option<String> {
    let cached = read_cache(&cache_path()?)?;
    update_notice(env!("CARGO_PKG_VERSION"), &cached.latest_tag)
}

/// Re-check the latest release in the background when the cache has expired,
/// calling `notify` only when the notice actually changes (a fresh "new
/// version" line, not a repeat) so a running session can show it live.
///
/// `current` is what [`cached_notice`] returned at startup. The task is
/// fire-and-forget: a process that exits first merely loses the check.
pub(crate) fn spawn_refresh(current: Option<String>, notify: impl FnOnce(String) + Send + 'static) {
    let Some(path) = cache_path() else {
        return;
    };
    if let Some(cached) = read_cache(&path)
        && cache_is_fresh(&cached, unix_now())
    {
        return;
    }
    let Ok(runtime) = tokio::runtime::Handle::try_current() else {
        return;
    };
    runtime.spawn(async move {
        let Ok(release) = latest_release().await else {
            // Offline, rate-limited, or GitHub is down: keep any previous cache
            // so an existing notice survives, and retry on a later launch.
            return;
        };
        let refreshed = CachedCheck {
            checked_at: unix_now(),
            latest_tag: release.tag_name.clone(),
        };
        if write_cache(&path, &refreshed).is_err() {
            tracing::debug!("could not persist the update check");
        }
        if let Some(notice) = update_notice(env!("CARGO_PKG_VERSION"), &release.tag_name)
            && Some(&notice) != current.as_ref()
        {
            notify(notice);
        }
    });
}

fn current_host_target() -> Option<&'static str> {
    host_target(std::env::consts::OS, std::env::consts::ARCH)
}

async fn latest_release() -> Result<Release> {
    // Update can run before a provider client has initialized rustls.
    let _ = rustls::crypto::ring::default_provider().install_default();
    let client = reqwest::Client::builder()
        .user_agent(concat!("Harness/", env!("CARGO_PKG_VERSION")))
        .timeout(Duration::from_secs(8))
        .build()
        .context("create GitHub release client")?;
    client
        .get(RELEASE_API)
        .send()
        .await
        .context("contact GitHub Releases")?
        .error_for_status()
        .context("GitHub Releases returned an error")?
        .json()
        .await
        .context("parse GitHub's latest release response")
}

/// Install the latest official release for this host, after validating its
/// checksum and version. The existing executable is replaced only at the final
/// atomic rename, after the full download has been verified.
pub(crate) async fn run() -> Result<()> {
    let target = current_host_target().ok_or_else(|| {
        anyhow::anyhow!(
            "self-update is not supported on {} {}; download a compatible release from {RELEASES}",
            std::env::consts::OS,
            std::env::consts::ARCH
        )
    })?;
    let release = latest_release().await?;
    let version = release
        .tag_name
        .strip_prefix('v')
        .unwrap_or(&release.tag_name);
    let parsed =
        semver::Version::parse(version).context("latest release has an invalid version tag")?;
    ensure!(
        parsed.pre.is_empty(),
        "latest release is a prerelease, so it cannot be installed automatically"
    );
    ensure!(
        is_newer(env!("CARGO_PKG_VERSION"), &release.tag_name),
        "Harness {version} is not newer than the running version {}",
        env!("CARGO_PKG_VERSION")
    );

    let archive_name = format!("harness-{}-{target}.tar.gz", release.tag_name);
    let checksum_name = "SHA256SUMS";
    let archive_url = release
        .assets
        .iter()
        .find(|asset| asset.name == archive_name)
        .map(|asset| asset.browser_download_url.as_str())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "release {} has no compatible asset {archive_name}",
                release.tag_name
            )
        })?;
    let checksum_url = release
        .assets
        .iter()
        .find(|asset| asset.name == checksum_name)
        .map(|asset| asset.browser_download_url.as_str())
        .ok_or_else(|| {
            anyhow::anyhow!("release {} does not include SHA256SUMS", release.tag_name)
        })?;

    let client = reqwest::Client::builder()
        .user_agent(concat!("Harness/", env!("CARGO_PKG_VERSION")))
        .timeout(Duration::from_secs(120))
        .build()?;
    let archive = client
        .get(archive_url)
        .send()
        .await?
        .error_for_status()?
        .bytes()
        .await?;
    let sums = client
        .get(checksum_url)
        .send()
        .await?
        .error_for_status()?
        .text()
        .await?;
    let expected = checksum_for(&sums, &archive_name)?;
    let actual = format!("{:x}", sha2::Sha256::digest(&archive));
    ensure!(
        actual == expected,
        "checksum verification failed for {archive_name}"
    );

    let temp = TempUpdate::new()?;
    let archive_path = temp.path.join(&archive_name);
    std::fs::write(&archive_path, &archive).context("save downloaded release archive")?;
    let package = format!("harness-{}-{target}", release.tag_name);
    validate_archive(&archive_path, &package)?;
    let extract = ProcessCommand::new("tar")
        .args(["-xzf"])
        .arg(&archive_path)
        .arg("-C")
        .arg(&temp.path)
        .status()
        .context("extract release archive (tar is required)")?;
    ensure!(extract.success(), "could not extract release archive");
    let downloaded = temp.path.join(&package).join("harness");
    ensure!(
        downloaded.is_file() && !downloaded.is_symlink(),
        "release archive does not contain a regular harness executable"
    );
    let reported = ProcessCommand::new(&downloaded)
        .arg("--version")
        .output()
        .context("validate downloaded Harness executable")?;
    ensure!(
        reported.status.success(),
        "downloaded Harness executable failed its version check"
    );
    let reported = String::from_utf8_lossy(&reported.stdout).trim().to_owned();
    ensure!(
        reported == format!("harness {version}"),
        "downloaded executable reported unexpected version: {reported}"
    );

    let running = std::env::current_exe().context("locate the running Harness executable")?;
    let launch_parent = running
        .parent()
        .ok_or_else(|| anyhow::anyhow!("running executable has no parent directory"))?;
    let launch_path = launch_parent.join("harness");
    // Do not replace a different path (for example, a symlinked alias) or an
    // installation whose directory is not writable.
    let running_real = std::fs::canonicalize(&running).context("resolve running executable")?;
    let launch_real =
        std::fs::canonicalize(&launch_path).context("resolve installed executable")?;
    ensure!(
        running_real == launch_real,
        "the running executable is not the `harness` binary at {}; refusing to replace it",
        launch_path.display()
    );
    // Replace the real file, not a symlink that points at it: renaming over
    // the link (as on macOS, where current_exe can return the link path)
    // turned it into a regular file and left the real install untouched.
    let install_path = running_real;
    let parent = install_path
        .parent()
        .ok_or_else(|| anyhow::anyhow!("installed executable has no parent directory"))?;
    let staged = parent.join(format!(".harness.update.{}.tmp", std::process::id()));
    let _ = std::fs::remove_file(&staged);
    std::fs::copy(&downloaded, &staged)
        .context("stage verified update beside existing installation")?;
    let mut permissions = std::fs::metadata(&staged)?.permissions();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        permissions.set_mode(0o755);
    }
    std::fs::set_permissions(&staged, permissions)?;
    if let Err(error) = std::fs::rename(&staged, &install_path) {
        let _ = std::fs::remove_file(&staged);
        return Err(error).context("atomically replace installed Harness executable");
    }
    println!("Updated Harness to {version} at {}", install_path.display());
    Ok(())
}

fn checksum_for(checksums: &str, archive_name: &str) -> Result<String> {
    let mut matches = checksums.lines().filter_map(|line| {
        let mut fields = line.split_whitespace();
        let hash = fields.next()?;
        let name = fields.next()?.trim_start_matches('*');
        (name == archive_name).then(|| hash.to_ascii_lowercase())
    });
    let hash = matches
        .next()
        .ok_or_else(|| anyhow::anyhow!("release checksums do not contain {archive_name}"))?;
    ensure!(
        matches.next().is_none(),
        "release checksums contain duplicate entries for {archive_name}"
    );
    ensure!(
        hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()),
        "invalid SHA-256 checksum for {archive_name}"
    );
    Ok(hash)
}

fn validate_archive(archive: &Path, package: &str) -> Result<()> {
    let listing = ProcessCommand::new("tar")
        .arg("-tzf")
        .arg(archive)
        .output()
        .context("inspect release archive (tar is required)")?;
    ensure!(
        listing.status.success(),
        "release archive is not a valid tar.gz"
    );
    let members =
        String::from_utf8(listing.stdout).context("release archive contains invalid paths")?;
    let mut binary_count = 0;
    for member in members.lines() {
        match member {
            name if name == package
                || name == format!("{package}/")
                || name == format!("{package}/README.md")
                || name == format!("{package}/LICENSE")
                || name == format!("{package}/assets/")
                || name == format!("{package}/assets/header.png") => {}
            name if name == format!("{package}/harness") => binary_count += 1,
            _ => bail!("unexpected release archive member: {member}"),
        }
    }
    ensure!(
        binary_count == 1,
        "release archive must contain exactly one harness executable"
    );
    Ok(())
}

struct TempUpdate {
    path: PathBuf,
}
impl TempUpdate {
    fn new() -> Result<Self> {
        let path = std::env::temp_dir().join(format!(
            "harness-update-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        std::fs::create_dir(&path).context("create temporary update directory")?;
        Ok(Self { path })
    }
}
impl Drop for TempUpdate {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn newer_release_version_is_detected_without_a_v_prefix() {
        assert!(is_newer("0.5.4", "v0.5.5"));
        assert!(!is_newer("0.5.4", "v0.5.4"));
        assert!(!is_newer("0.5.4", "v0.5.3"));
    }

    #[test]
    fn invalid_or_prerelease_tags_are_not_offered_as_stable_updates() {
        assert!(!is_newer("0.5.4", "latest"));
        assert!(!is_newer("0.5.4", "v0.5.5-rc.1"));
    }

    #[test]
    fn release_assets_match_only_supported_host_targets() {
        assert_eq!(
            host_target("linux", "x86_64"),
            Some("x86_64-unknown-linux-gnu")
        );
        assert_eq!(
            host_target("linux", "aarch64"),
            Some("aarch64-unknown-linux-gnu")
        );
        assert_eq!(
            host_target("macos", "aarch64"),
            Some("aarch64-apple-darwin")
        );
        assert_eq!(host_target("macos", "x86_64"), Some("x86_64-apple-darwin"));
        assert_eq!(host_target("windows", "x86_64"), None);
    }

    #[test]
    fn update_notice_is_absent_when_current_or_unsupported() {
        assert_eq!(update_notice("0.5.4", "v0.5.4"), None);
        assert_eq!(
            update_notice("0.5.4", "v0.5.5"),
            Some("New version available: v0.5.5 (run `harness update`)".into())
        );
    }

    #[test]
    fn checksum_parser_requires_a_unique_valid_entry() {
        let sums = format!("{}  harness-v1-x.tar.gz\n", "a".repeat(64));
        assert_eq!(
            checksum_for(&sums, "harness-v1-x.tar.gz").unwrap(),
            "a".repeat(64)
        );
        assert!(checksum_for("bad  harness-v1-x.tar.gz", "harness-v1-x.tar.gz").is_err());
        assert!(checksum_for(&format!("{sums}{sums}"), "harness-v1-x.tar.gz").is_err());
    }

    #[test]
    fn cached_checks_are_fresh_for_one_interval_only() {
        let cached = CachedCheck {
            checked_at: 1_000,
            latest_tag: "v0.5.5".into(),
        };
        assert!(cache_is_fresh(&cached, 1_000));
        assert!(cache_is_fresh(
            &cached,
            1_000 + CHECK_INTERVAL.as_secs() - 1
        ));
        assert!(!cache_is_fresh(&cached, 1_000 + CHECK_INTERVAL.as_secs()));
        // A clock that moved backwards must not pin the cache forever.
        assert!(cache_is_fresh(&cached, 10));
    }

    #[test]
    fn cache_round_trips_through_disk() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join("update-check.json");
        assert_eq!(read_cache(&path), None);
        let cached = CachedCheck {
            checked_at: 42,
            latest_tag: "v9.9.9".into(),
        };
        write_cache(&path, &cached).unwrap();
        let loaded = read_cache(&path).unwrap();
        assert_eq!(loaded.checked_at, 42);
        assert_eq!(loaded.latest_tag, "v9.9.9");
        // No temp file is left behind by the atomic rename.
        assert_eq!(
            std::fs::read_dir(path.parent().unwrap()).unwrap().count(),
            1
        );
    }

    #[test]
    fn corrupt_cache_reads_as_absent_instead_of_failing_startup() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("update-check.json");
        std::fs::write(&path, "{not json").unwrap();
        assert_eq!(read_cache(&path), None);
    }
}
