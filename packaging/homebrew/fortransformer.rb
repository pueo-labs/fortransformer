# Homebrew formula for fortransformer (tap or homebrew-core submission)
# Before submitting:
#   1. Update `url` and `version` to the final release tag (e.g. v1.0.0).
#   2. Compute the tarball SHA-256:
#        curl -fsSL https://github.com/pueo-labs/fortransformer/archive/refs/tags/v1.0.0.tar.gz | shasum -a 256
#   3. Replace REPLACE_WITH_RELEASE_TARBALL_SHA256 with the computed hex digest.

class Fortransformer < Formula
  desc "Zero-dependency transformer inference engine in 100% standard Fortran 2018"
  homepage "https://github.com/pueo-labs/fortransformer"
  url "https://github.com/pueo-labs/fortransformer/archive/refs/tags/v1.0.0-rc6.tar.gz"
  sha256 "REPLACE_WITH_RELEASE_TARBALL_SHA256"
  license "Apache-2.0"
  head "https://github.com/pueo-labs/fortransformer.git", branch: "main"

  depends_on "fpm" => :build
  depends_on "gcc"

  def install
    fc = Formula["gcc"].opt_bin/"gfortran"
    system "fpm", "test", "--compiler", fc
    rm_r "build"
    system "fpm", "install", "--compiler", fc, "--profile", "release", "--prefix", prefix
  end

  test do
    assert_match "fortransformer", shell_output("#{bin}/fortransformer --version")
    assert_match "host_endian", shell_output("#{bin}/fortransformer doctor")
  end
end
