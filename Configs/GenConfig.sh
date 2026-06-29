#~/bin/bash

for Noise in "${@:2}"; do
	sed "s/Noise_Name/$Noise/g" $1.ini > $Noise'_'$1.ini
done
