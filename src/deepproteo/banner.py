import os
import platform
import sys

COLOR = "\033[34m"
RE = "\033[39m"

_ASCII_BANNER = "\n".join(
    [
        rf"{COLOR} _____                   ______           _",
        r"(____ \                 (_____ \         | |",
        r" _   \ \ ____ ____ ____  _____) )___ ___ | |_  ____ ___",
        r"| |   | / _  ) _  )  _ \|  ____/ ___) _ \|  _)/ _  ) _  \ ",
        r"| |__/ ( (/ ( (/ /| | | | |   | |  | |_| | |_( (/ / |_| |",
        r"|_____/ \____)____) ||_/|_|   |_|   \___/ \___)____)___/",
        rf"                  |_|                                    {RE}",
        "\n",
    ]
)

_MIN_TERMINAL_WIDTH = 75


def print_banner(logfile=sys.stdout):
    """Prints the ASCII banner to the given file handle."""

    if platform.system() == "Windows":
        os.system("color")
    try:
        print_ascii_banner = os.get_terminal_size().columns >= _MIN_TERMINAL_WIDTH
    except OSError:
        print_ascii_banner = False

    if print_ascii_banner:
        print(_ASCII_BANNER, file=logfile)
    else:
        print(f"\n{COLOR}DeepProteo{RE}\n{COLOR}▀▀▀▀▀▀▀▀▀▀{RE}", file=logfile)
