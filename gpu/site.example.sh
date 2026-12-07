# Copy to gpu/site.sh (not in git) to run the GPU steps on a SLURM cluster instead of this machine.
# sync.sh pushes gpu/ (this file included) to $STORE/gpu/ on the cluster, and the scripts read it there too.
# Example: Chalmers C3SE's Vera, where the film was made. Values in <> are yours.
GPU_HOST=vera1.c3se.chalmers.se             # the login node you ssh to
GPU_USER=<your user name>
GPU_SOCK=$HOME/.ssh/vera.sock               # open it with: ssh -M -S $GPU_SOCK -o ControlPersist=8h -fN $GPU_USER@$GPU_HOST
ACCOUNT=<your SLURM account>                # sbatch -A (on C3SE: projinfo)
SLURM_GPUS=A40:1                            # one 48 GB GPU; Kimodo needs ~17 GB, the voices ~10 GB
STORE=/cephyr/NOBACKUP/groups/<your group>/psx-anim   # project storage on the cluster
