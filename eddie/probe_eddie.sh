#!/bin/bash
# Run this on an Eddie LOGIN node (login01 / login02) and send back the output. It only reads
# things -- it submits nothing and installs nothing.
#   bash eddie/probe_eddie.sh 2>&1 | tee eddie_probe.txt
#
# It collects what the wiki does not tell us: storage quotas, whether pixi exists, what modules are
# available, and whether the login node can reach the internet. The GPU driver version needs
# probe_gpu_node.sge instead, since login nodes have no GPU.

hr() { printf '\n===== %s =====\n' "$1"; }

hr "who and where"
hostname; whoami; pwd; echo "HOME=$HOME"

hr "GPU node summary (the documented command)"
qstat -F gpu,gpu-mig,gputype,h_rss -q gpu 2>&1 | head -60

hr "parallel environments (expect sharedmem, interactivemem)"
qconf -spl 2>&1 | head -20

hr "my default compute project (expect uoe_baseline unless you have a paid project)"
qconf -suser "$USER" 2>&1 | grep -i -E 'default_project|name' || echo "(could not read user config)"

hr "am I in any priority/IGC project?"
qconf -sprjl 2>&1 | head -30

hr "STORAGE: scratch"
ls -d "/exports/eddie/scratch/$USER" 2>&1
df -h "/exports/eddie/scratch/$USER" 2>&1

hr "STORAGE: home (small - do NOT put the pixi environment here)"
df -h "$HOME" 2>&1
echo "--- quota ---"
quota -s 2>&1 | head -20

hr "STORAGE: IGC/IGMM datastore + any staging space"
ls -d /exports/igmm/datastore 2>&1
ls -d /exports/igmm/eddie 2>&1
df -h /exports/igmm/datastore 2>&1

hr "is pixi already available?"
command -v pixi && pixi --version || echo "pixi NOT on PATH - we install it to scratch"

hr "modules: cuda / anaconda / python"
. /etc/profile.d/modules.sh 2>/dev/null
module avail 2>&1 | grep -i -E 'cuda|anaconda|python|miniforge|mamba' | head -30

hr "INTERNET from the login node (needed for pixi install + caching model weights)"
env | grep -i proxy || echo "(no proxy variables set)"
echo "--- direct HTTPS (Anaconda's curl is broken on this cluster, so use /usr/bin/curl) ---"
/usr/bin/curl -sS -o /dev/null -w 'pypi.org: %{http_code} in %{time_total}s\n' --max-time 20 https://pypi.org/simple/ 2>&1
/usr/bin/curl -sS -o /dev/null -w 'ebi.ac.uk: %{http_code} in %{time_total}s\n' --max-time 20 https://www.ebi.ac.uk/ 2>&1
echo "--- via the ECDF proxy, in case the direct attempt failed ---"
https_proxy=http://proxy.ecdf.ed.ac.uk:3128 /usr/bin/curl -sS -o /dev/null \
  -w 'pypi.org via proxy: %{http_code}\n' --max-time 20 https://pypi.org/simple/ 2>&1

hr "does this Grid Engine take array jobs with -t / -tc?"
man qsub 2>/dev/null | grep -A2 -E '^\s+-t\s|^\s+-tc\s' | head -20 || echo "(no man page here)"

hr "done"
