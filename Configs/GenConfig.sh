#!/bin/bash

# Invoke with bash GenConfig.sh TEMPLATE NOISE... from the template directory.
# Replaces Noise_Name in TEMPLATE.ini and overwrites each NOISE_TEMPLATE.ini.
# Arguments must be safe unquoted filenames and sed replacement strings.

for Noise in "${@:2}"; do
	sed "s/Noise_Name/$Noise/g" $1.ini > $Noise'_'$1.ini
done
