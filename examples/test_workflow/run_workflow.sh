#!/bin/bash

ROOT_DIR=/home/jxlian/Projects/electrolyte-infiltration-simulator/
PY_EXEC=/home/jxlian/Projects/ELEVATE/electrolyte-infiltration/.venv_infiltration/bin/python3
WORK_DIR=`pwd`


# 1. Generate the segmented structure file (input/*.dat)

## 1.a. From scratch
#python make_demo_geometry.py

## 1.b. From YADE output (.csv) file
echo "What is your initial geometry file (YADE .csv) ?"
read fileName


if [ ! -f "input/input_palabos.dat" ]; then

	if [ ! -f "input/$filename" ]; then
		
		echo "ERROR: $filename not found in 'input' directory. Stop here."
		exit 1
	fi

	$PY_EXEC yade2palabos.py input/$fileName -o input/input_palabos.dat --voxel-size 0.05 --header sidecar

else
	echo "input_palabos.dat already exists. Skipped."
fi


## 2. Run the two-phase solver

if [ ! -d "output" ]; then

	echo "output directory not found. Create one."
	mkdir output

fi


if [ ! -f "*vti" ]; then

	echo "vti files not found. Start run-two-phase simulation."
	PYTHONPATH=$ROOT_DIR/python $PY_EXEC -m porousmedia run-two-phase input.xml --cwd $WORK_DIR --ranks 1
else
	echo "vti files already exist. Skipped."

fi


## 3. Post-process the density files

if [ ! -f "output/Sw.csv" ]; then

	echo "Sw.csv file not found. Start the postprocessing."
	PYTHONPATH=$ROOT_DIR/python $PY_EXEC -m porousmedia postprocess output --skeleton-at-breakthrough	
else
	echo "Sw.csv file already exists. Skipped."

fi


## 4. Generate wetting saturation curve

if [ ! -f "Sw_Pc.png" ]; then

	echo "Sw_Pc.png file not found. Calculate the saturation curve and plot."
	$PY_EXEC plot_saturation_curve.py input.xml output
else
	echo "Sw_Pc.png already exists. Skipped."

fi


echo "Simulation workflow completed."
