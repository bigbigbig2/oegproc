"""Tag Windows wheels containing the checked-in x64 native libraries."""

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel


class NativeWheel(bdist_wheel):
    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self):
        _, _, platform = super().get_tag()
        if platform != "win_amd64":
            raise ValueError("The bundled native libraries require a Windows x64 wheel")
        return "py3", "none", platform


setup(cmdclass={"bdist_wheel": NativeWheel})
