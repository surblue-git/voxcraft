# VoxCraft ASR server supervisor (Windows Task Scheduler).
#
# Registers a per-user scheduled task that runs autostart.cmd at logon and
# then every N minutes. autostart.cmd exits immediately when the port is
# already served, so the task never fights a running server. Double
# registration is safe (Register-ScheduledTask -Force overwrites).
#
#   .\install-supervisor.ps1                 # register (logon + every 5 min)
#   .\install-supervisor.ps1 -IntervalMinutes 10
#   .\install-supervisor.ps1 -Status         # show task + server state
#   .\install-supervisor.ps1 -Uninstall      # remove the task
#
# No admin rights needed (per-user task). System settings are not changed.
# The PC must stay powered on and logged in while you are away; sleep or
# hibernate suspends the scheduler, so disable them for unattended use.
#
# IMPORTANT: this supervisor only STARTS a stopped server. It never stops
# or kills anything, for the same reasons as control.ps1:
# - Stop-Process is not graceful on Windows. Killing mid-transcription
#   loses audio, and a periodic task cannot know a session is recording.
# - A listening-but-hung server keeps its port, so the start path skips it
#   (fail-closed, same rule as control.ps1). Hang recovery stays manual:
#   run .\control.ps1 status from home, then restart when idle.
#
# MAINTAINER / AI NOTE:
# - Keep this file ASCII-only. Windows PowerShell 5.1 reads UTF-8 files
#   without a BOM as the system code page; Japanese text then corrupts the
#   output and can break parsing. Japanese docs belong in README.md.
# - Do not add a "restart if unhealthy" action. See above.
# - autostart.vbs (which runs autostart.cmd hidden) is the only action
#   payload: it owns the port check, the log rotation guard, and the .venv
#   fallback. Do not duplicate them here. Do not point the action at cmd.exe
#   directly: the console would be visible in the user session.

[CmdletBinding()]
param(
    [switch]$Uninstall,
    [switch]$Status,

    [ValidateRange(1, 120)]
    [int]$IntervalMinutes = 5
)

$ErrorActionPreference = "Stop"

$voxcraftTaskName = "VoxCraft ASR Server"
$voxcraftServerDir = Split-Path -Parent $MyInvocation.MyCommand.Path
# Hidden entry point on purpose: wscript runs autostart.cmd with no visible
# console. Running cmd.exe directly would pop a console window in the user
# session on every repetition (and keep one open while the server lives).
$voxcraftLauncher = Join-Path $voxcraftServerDir "autostart.vbs"
$voxcraftPort = if ($env:VOXCRAFT_PORT) { [int]$env:VOXCRAFT_PORT } else { 8760 }

function Get-VoxCraftTask {
    $task = Get-ScheduledTask -TaskName $voxcraftTaskName -ErrorAction SilentlyContinue
    return $task
}

function Show-VoxCraftSupervisorStatus {
    $task = Get-VoxCraftTask
    if ($null -eq $task) {
        Write-Host "Supervisor: not registered (run .\install-supervisor.ps1 to register)"
    } else {
        $info = Get-ScheduledTaskInfo -InputObject $task -ErrorAction SilentlyContinue
        Write-Host ("Supervisor: registered (State={0}, Path={1})" -f $task.State, $task.TaskPath)
        if ($null -ne $info) {
            Write-Host ("  Last run: {0} (result {1})" -f $info.LastRunTime, $info.LastTaskResult)
            Write-Host ("  Next run: {0}" -f $info.NextRunTime)
        }
        foreach ($trigger in @($task.Triggers)) {
            $rep = ""
            if ($null -ne $trigger.Repetition -and $null -ne $trigger.Repetition.Interval) {
                $rep = $trigger.Repetition.Interval.ToString()
            }
            Write-Host ("  Trigger: {0} (repetition {1})" -f $trigger.CimClass.CimClassName, $rep)
        }
    }

    $listening = (netstat -ano | Select-String ":$voxcraftPort\s" | Select-String "LISTENING")
    if ($listening) {
        Write-Host "Server: running (port $voxcraftPort)"
    } else {
        Write-Host "Server: stopped (port $voxcraftPort)"
    }
}

if ($Status) {
    Show-VoxCraftSupervisorStatus
    return
}

if ($Uninstall) {
    $task = Get-VoxCraftTask
    if ($null -eq $task) {
        Write-Host "Supervisor is not registered."
    } else {
        Unregister-ScheduledTask -TaskName $voxcraftTaskName -Confirm:$false
        Write-Host "Supervisor unregistered: $voxcraftTaskName"
    }
    return
}

if (-not (Test-Path -LiteralPath $voxcraftLauncher)) {
    throw "Launcher not found: $voxcraftLauncher"
}

$action = New-ScheduledTaskAction `
    -Execute "wscript.exe" `
    -Argument ('"{0}"' -f $voxcraftLauncher) `
    -WorkingDirectory $voxcraftServerDir

# Triggers (two, both repeating forever):
#   1. At logon (1 min delay so the desktop settles).
#   2. Once, a few minutes after registration. A logon trigger only fires on a
#      real logon: if the task is registered (or the PC wakes) mid-session,
#      trigger 1 never fires until the next logon, and an on-demand start
#      creates only a one-shot with no repetition series. Trigger 2 closes
#      that gap so a live repetition series always exists.
# NOTE: a fresh trigger has Repetition=$null on PowerShell 5.1, so the
# repetition pattern is borrowed from a throwaway Once trigger and assigned.
$logonTrigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$logonTrigger.Delay = "PT1M"
$logonTrigger.Repetition = (New-ScheduledTaskTrigger `
    -Once -At (Get-Date).AddMinutes(1) `
    -RepetitionInterval (New-TimeSpan -Minutes $IntervalMinutes)).Repetition
# No Repetition.Duration on purpose: an empty duration means "repeat forever"
# and is the only form the scheduler accepts here. Explicit huge durations
# (even the documented max) are rejected in the task XML.
$soonTrigger = New-ScheduledTaskTrigger `
    -Once -At (Get-Date).AddMinutes(2) `
    -RepetitionInterval (New-TimeSpan -Minutes $IntervalMinutes)
$triggers = @($logonTrigger, $soonTrigger)

$principal = New-ScheduledTaskPrincipal `
    -UserId $env:USERNAME `
    -LogonType Interactive `
    -RunLevel Limited

$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -RestartCount 3 `
    -RestartInterval (New-TimeSpan -Minutes 1)
# ExecutionTimeLimit Zero = no limit. The cmdlet default is 72 hours, which
# kills the hosted server three days in (observed: forrtl window-CLOSE abort,
# result 0xC000013A). RestartCount covers genuine crashes between repetitions.

try {
    Register-ScheduledTask `
        -TaskName $voxcraftTaskName `
        -Action $action `
        -Trigger $triggers `
        -Principal $principal `
        -Settings $settings `
        -Description "VoxCraft recognition server: start if stopped (never stops anything)." `
        -Force | Out-Null
} catch {
    throw ("Could not register the scheduled task: {0} " -f $_ +
        "(Non-admin registration is per-user; do not run this as Administrator.)")
}

Write-Host "Supervisor registered: $voxcraftTaskName"
Write-Host "  Runs at logon and every $IntervalMinutes min (hidden, no console window)."
Write-Host "  Starts the server only when port $voxcraftPort is free. Never stops it."
Write-Host ""
Write-Host "Keep this PC powered on, logged in, and not sleeping while you are away."
Write-Host "Status: .\install-supervisor.ps1 -Status"
Write-Host "Remove: .\install-supervisor.ps1 -Uninstall"
