param(
    [ValidateSet('simulation', 'real')]
    [string]$Mode = 'simulation',
    [string]$SshTarget = $env:TIANJI_SSH_TARGET
)
$ErrorActionPreference = 'Stop'

function Connect-WebTunnel([int]$Port, [string]$Target) {
    if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
        return
    }
    if ([string]::IsNullOrWhiteSpace($SshTarget) -or $SshTarget -notmatch '^[a-zA-Z0-9_][a-zA-Z0-9_.@:\[\]-]*$') {
        throw 'Set TIANJI_SSH_TARGET to your SSH host alias or user@host.'
    }
    $forward = '127.0.0.1:{0}:{1}' -f $Port, $Target
    $sshArguments = @('-N', '-L', $forward, '-o', 'BatchMode=yes',
        '-o', 'ExitOnForwardFailure=yes', '-o', 'ConnectTimeout=8',
        '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=3', $SshTarget)
    $tunnel = Start-Process -FilePath (Get-Command ssh.exe).Source -ArgumentList $sshArguments -WindowStyle Hidden -WorkingDirectory $env:SystemRoot -PassThru
    $deadline = [DateTime]::UtcNow.AddSeconds(15)
    while ([DateTime]::UtcNow -lt $deadline) {
        $tunnel.Refresh()
        if ($tunnel.HasExited) {
            throw "SSH tunnel failed for local port $Port. Check the SSH key and server connection."
        }
        if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
            return
        }
        Start-Sleep -Milliseconds 250
    }
    Stop-Process -InputObject $tunnel
    throw "Timed out opening local port $Port."
}

try {
    Connect-WebTunnel 8350 '127.0.0.1:8350'
    $agent = 'http://127.0.0.1:8350'
    $state = Invoke-RestMethod -Uri "$agent/api/state" -TimeoutSec 10
    if ($state.simulation.runtime_mode -notin @('real', 'simulation')) {
        Write-Warning "Agent is online. Base has no fresh mode or feedback. Opening experiment replay."
        Start-Process "$agent/#replay"
        return
    }
    if ($state.simulation.runtime_mode -ne $Mode) {
        throw "Agent reports '$($state.simulation.runtime_mode)'; requested '$Mode'. Check the Base and Agent startup modes."
    }
    $manifest = Invoke-RestMethod -Uri "$agent/api/manifest" -TimeoutSec 10
    $public = [Uri]$manifest.base_url
    if ($public.Scheme -ne 'http' -or -not $public.IsLoopback) {
        throw "The configured browser Base URL is not local: $public"
    }
    $serverBase = [Uri]$state.simulation.base_url
    if (-not $serverBase.IsAbsoluteUri -or $serverBase.Scheme -ne 'http' -or $serverBase.UserInfo) {
        throw 'Agent did not return a valid Base endpoint for forwarding.'
    }
    $target = '{0}:{1}' -f $serverBase.Host, $serverBase.Port
    $boundPath = ([Uri]$manifest.console_url).PathAndQuery
    function Test-BaseForward([int]$Port) {
        try {
            $reply = Invoke-WebRequest -UseBasicParsing -Method Head -MaximumRedirection 0 -TimeoutSec 3 -Uri "http://127.0.0.1:$Port$boundPath"
            return $reply.StatusCode -eq 204
        } catch { return $false }
    }
    $basePort = $public.Port
    Connect-WebTunnel $basePort $target
    if (-not (Test-BaseForward $basePort)) {
        # Keep a previously opened tunnel intact for the other Base.
        $basePort = if ($Mode -eq 'simulation') { 18352 } else { 18353 }
        Connect-WebTunnel $basePort $target
        if (-not (Test-BaseForward $basePort)) {
            throw "Cannot reach the selected Base through local ports $($public.Port) or $basePort."
        }
    }
    Start-Process "$agent/?basePort=$basePort"
}
catch {
    Write-Error ("Cannot open Tianji Agent. " + $_.Exception.Message) -ErrorAction Continue
    exit 1
}
