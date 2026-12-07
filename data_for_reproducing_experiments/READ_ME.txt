shapefile: these are the study site moraine and glacier shapefiles required to create the figures.

source files: these are the data that need to be copied into each simulation foler in the script '2
_create_params_files'. It contains the netCDFs of each study site, custom IGM modules for producing a synthetic climate field and pdd smb and a job script for running the simulation.

hugonnet_smb.tif: (Hugonnet et al., 2021) - observational smb dataset used to score the present-day validatin simulations

millan_velocity.tif: (Millan et al., 2022) - observational surface velocity dataset used to score the present-day validatin simulations

Rio Betbeder AWS raw data: temperature data from the Rio Betbeder met station downloaded from (https://snia.mop.gob.cl/BNAConsultas/reportes) 

run_all_jobs.sh: job script that automates the submission of jobs, running all simulations within a simulation folder. This should be saved alongside the simulation folders in each study site experiment.

WAIS_temp_proxy.csv: (Buizert et al., 2021) - WD2014 ice core record, calibrated to absolute cooling in Antarctica. This is used to scale the regional air temperature change in the transient ACR simulations, following equation 5 in the main paper, or script '2_create_simple_climate_change_array' to generate the time-evolving temperature offset for the corresponding temperature multiplier in each simulation.