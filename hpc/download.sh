#!/usr/bin/env bash
# Downloads the dataset (7.1 GB, one ZIP; it is never unpacked) and checks that it arrived complete.
# Safe to run again: a finished download is only checked, an interrupted one continues.
#
#   bash hpc/download.sh
{
set -euo pipefail
cd "$(dirname "$0")/.."
URL=https://ndownloader.figshare.com/files/71930398
FILE=locomotion-bids-v1.0.3.zip
BYTES=7088449836
MD5=07635ec4d9a2aed1cbf2c403b8838f51
mkdir -p data

# already downloaded next to the project (for example in ~/Medical/data)? then use that copy
if [ ! -e "data/$FILE" ] && [ -f "../data/$FILE" ]; then
    ln -s "../../data/$FILE" "data/$FILE"
    echo "using $(realpath "../data/$FILE")"
fi

size() { stat -Lc %s "data/$FILE" 2> /dev/null || echo 0; }
if [ -f "data/$FILE.ok" ] && [ "$(size)" = "$BYTES" ]; then
    echo "dataset is complete: data/$FILE"
    exit 0
fi
for _ in 1 2 3 4 5; do
    if [ "$(size)" -ge "$BYTES" ]; then break; fi
    if pgrep -u "$(id -u)" -f "curl.*$FILE" > /dev/null; then
        echo "another download of this file is running; waiting for it ($(( $(size) / 1000000 )) of 7088 MB)"
        while pgrep -u "$(id -u)" -f "curl.*$FILE" > /dev/null; do sleep 15; done
        continue
    fi
    curl -L --fail -C - --retry 20 --retry-delay 5 -o "$(realpath -m "data/$FILE")" "$URL" || sleep 10
done
echo "checking the file (about a minute)"
if [ "$(md5sum < "data/$FILE" | cut -d' ' -f1)" != "$MD5" ]; then
    echo "The download is damaged ($(size) of $BYTES bytes). Delete it and run this again:  rm $(realpath "data/$FILE")"
    exit 1
fi
touch "data/$FILE.ok"
echo "dataset is complete: data/$FILE"
exit
}
