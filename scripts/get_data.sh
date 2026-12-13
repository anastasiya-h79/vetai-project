#!/bin/sh
# Скачивает открытые руководства ABCD в data/ (в репозиторий PDF не входят)
set -e
cd "$(dirname "$0")/../data"
get() { curl -fL -A "Mozilla/5.0" -o "$1" "$2"; }
get panleukopenia.pdf "https://www.abcdcatsvets.org/guideline-for-feline-panleukopenia/?pdf=3225"
get herpesvirus.pdf "https://abcdcatsvets.org/guideline-for-feline-herpesvirus-infection/?pdf=4829"
get calicivirus.pdf "https://www.abcdcatsvets.org/guideline-for-feline-calicivirus-infection/?pdf=4847"
