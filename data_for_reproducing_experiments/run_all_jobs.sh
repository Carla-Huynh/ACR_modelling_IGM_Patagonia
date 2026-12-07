#!/bin/bash

# Submit simulations in chained chunks (max 100 queued at once)
# Skips folders where output.nc already exists (and is non-empty)

BASE="/exports/csce/datastore/geos/users/s2269120/PhD/IGM/igm/simulations/sobol/ECDI/ACR_no_enth"
START=1
END=640
CHUNK=50

echo "Chunked submission from $START to $END (chunk size=$CHUNK)"

current=$START
while [ $current -le $END ]; do
    last_jobid=""
    upper=$(( current + CHUNK - 1 ))
    [ $upper -gt $END ] && upper=$END
    echo "Submitting chunk $current..$upper"

    for n in $(seq $current $upper); do
        sim=$(printf "simulation_%03d" "$n")
        folder="$BASE/$sim"
        jobfile="$folder/job.sh"
        outfile="$folder/output.nc"

        # Skip if no job script
        if [ ! -f "$jobfile" ]; then
            echo "Skip $sim (no job.sh)"
            continue
        fi

        # Skip if output.nc already exists and is non-empty
        if [ -s "$outfile" ]; then
            echo "Skip $sim (output.nc present)"
            continue
        fi

        # Submit first job in chunk without dependency
        if [ -z "$last_jobid" ]; then
            jid=$( cd "$folder" && sbatch "$jobfile" | awk '{print $4}' )
        else
            jid=$( cd "$folder" && sbatch --dependency=afterany:$last_jobid "$jobfile" | awk '{print $4}' )
        fi

        if [[ "$jid" =~ ^[0-9]+$ ]]; then
            echo "Submitted $sim as job $jid (after $last_jobid)"
            last_jobid="$jid"
        else
            echo "Failed to parse job ID for $sim"
        fi
    done

    # If at least one job submitted in this chunk, wait for last to finish
    if [ -n "$last_jobid" ]; then
        echo "Waiting for last job $last_jobid of chunk to finish..."
        while squeue -h -j "$last_jobid" >/dev/null 2>&1; do
            sleep 60
        done
    else
        echo "No jobs submitted in this chunk (all skipped)."
    fi

    current=$(( upper + 1 ))
done

echo "All submission attempts complete."