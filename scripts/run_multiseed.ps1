# Multi-seed supernet run + standalone baselines + one-time test scoring. Run from the repo root.
#   .\scripts\run_multiseed.ps1 -Stage train        # 5 supernet seeds   (~2.6 h on an RTX 3060 laptop, estimate)
#   .\scripts\run_multiseed.ps1 -Stage standalone   # 3 archs x 3 seeds  (~1.5 h, estimate)
#   .\scripts\run_multiseed.ps1 -Stage test         # SPENDS THE TEST SPLIT: each checkpoint can be scored once
param([ValidateSet("data","train","standalone","test")][string]$Stage = "train")
$ErrorActionPreference = "Stop"
$cfg = "ofa_transformer/src/ofa_transformer/configs/multiseed.yaml"
$seeds = 0,1,2,3,4
$saSeeds = 0,1,2
$archs = "min","max","random:7"
switch ($Stage) {
  "data" {
    if (Test-Path runs/ofa_data_sv/data_manifest.json) { Write-Host "runs/ofa_data_sv exists: not re-preparing"; break }
    ofa-transformer prepare-data --config ofa_transformer/src/ofa_transformer/configs/multiseed_data.yaml
  }
  "train" {
    ofa-transformer train-supernet --config $cfg --seeds @seeds
  }
  "standalone" {
    foreach ($s in $saSeeds) { foreach ($a in $archs) {
      $tag = $a -replace ":","-"
      $dir = "runs/ofa_multiseed/sa-$tag-seed$s"
      if (Test-Path "$dir/metrics.json") { Write-Host "skip $dir (done)"; continue }
      ofa-transformer train-standalone --config $cfg --arch $a --variant ce_only --set seed=$s --set run.id=sa-$tag-seed$s
    } }
  }
  "test" {
    $ans = Read-Host "This scores the TEST split once per checkpoint and cannot be undone. Type YES"
    if ($ans -ne "YES") { throw "aborted" }
    foreach ($s in $seeds) {
      ofa-transformer evaluate --config $cfg --checkpoint runs/ofa_multiseed/ms-seed$s/supernet_best.pt --arch min --arch max --arch random:7
    }
    foreach ($s in $saSeeds) { foreach ($a in $archs) {
      $tag = $a -replace ":","-"
      ofa-transformer evaluate --config $cfg --checkpoint runs/ofa_multiseed/sa-$tag-seed$s/standalone_best.pt
    } }
  }
}
