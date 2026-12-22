# Homebrew formula for fortransformer (tap or homebrew-core submission)
# Digest covers the named source asset attached to the release.

class Fortransformer < Formula
  desc "Zero-dependency transformer inference engine in 100% standard Fortran 2018"
  homepage "https://github.com/pueo-labs/fortransformer"
  url "https://github.com/pueo-labs/fortransformer/releases/download/v1.6.1/fortransformer-source.tar.gz"
  sha256 "2642cf3e568f23460471320dbe4e72495532b34b1226aa21513fd1ba8c3be392"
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
