import sys

from cnn import main as uruchom_cnn


def main():
    uruchom_cnn(["ocen", *sys.argv[1:]])


if __name__ == "__main__":
    main()
