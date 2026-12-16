# Schedules the daily backup in Windows, which also starts WSL when needed and catches up after the PC was off.
# Run again to change the settings. To remove: Unregister-ScheduledTask -TaskName "monkeyNG backup"
param(
    [Parameter(Mandatory)] [string] $Distro,     # e.g. Debian
    [Parameter(Mandatory)] [string] $ProjectDir, # e.g. /home/me/projects/monkeyng
    [Parameter(Mandatory)] [string] $BackupDir,  # e.g. /mnt/c/Users/me/monkeyng-backups (must exist, no spaces)
    [string] $At = "02:00",
    [int] $KeepDays = 14
)
$ErrorActionPreference = "Stop"
$run = "python3 scripts/backup.py create --to $BackupDir --keep-days $KeepDays --wait-s 300 >> $BackupDir/backup.log 2>&1"
$action = New-ScheduledTaskAction -Execute "$env:SystemRoot\System32\wsl.exe" -Argument "-d $Distro --cd $ProjectDir -- bash -c `"$run`""
$trigger = New-ScheduledTaskTrigger -Daily -At $At
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 1)
Register-ScheduledTask -TaskName "monkeyNG backup" -Action $action -Trigger $trigger -Settings $settings -Force | Select-Object TaskName, State
