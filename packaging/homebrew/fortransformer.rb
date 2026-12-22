# Homebrew formula for fortransformer (tap or homebrew-core submission)
# Digest covers the named source asset attached to the release.

class Fortransformer < Formula
  desc "Zero-dependency transformer inference engine in 100% standard Fortran 2018"
  homepage "https://github.com/pueo-labs/fortransformer"
  url "https://github.com/pueo-labs/fortransformer/releases/download/v1.6.0/fortransformer-source.tar.gz"
  sha256 "c97e6ce3dd60d1c3e3f51c2bb14cc66bbbb76592213b08ea66d0daafc8689c1c"
  license "Apache-2.0"
  head "https://github.com/pueo-labs/fortransformer.git", branch: "main"

  depends_on "fpm" => :build
  depends_on "gcc"

  def install
    fc = formula_opt_bin("gcc")/"gfortran"
    system "fpm", "test", "--compiler", fc
    rm_r "build"
    system "fpm", "install", "--compiler", fc, "--profile", "release", "--prefix", prefix
  end

  test do
    assert_path_exists include/"fortransformer.mod"
    assert_path_exists lib/"libfortransformer.a"
    assert_match "fortransformer #{version}", shell_output("#{bin}/fortransformer --version")
    assert_match "language_rule", shell_output("#{bin}/fortransformer doctor")
  end
end
