param(
    [Parameter(Mandatory)]
    [string]$EngineRoot,
    [Parameter(Mandatory)]
    [string]$OutputDirectory,
    [ValidateSet('Win64', 'Linux')]
    [string]$TargetPlatform = 'Win64'
)

$ErrorActionPreference = 'Stop'
$engine = (Resolve-Path -LiteralPath $EngineRoot).ProviderPath
$uat = Join-Path $engine 'Engine\Build\BatchFiles\RunUAT.bat'
if (-not (Test-Path -LiteralPath $uat -PathType Leaf)) {
    throw "Expected an Unreal Engine installation at $engine"
}
$cookPlatform = 'Windows'
if ($TargetPlatform -eq 'Linux') {
    $cookPlatform = 'Linux'
    $linuxGameTarget = Join-Path $engine 'Engine\Binaries\Linux\UnrealGame.target'
    if (-not (Test-Path -LiteralPath $linuxGameTarget -PathType Leaf)) {
        throw 'Install the Linux target component for this Unreal Engine version in Epic Games Launcher.'
    }
}
$project = Join-Path $PSScriptRoot 'MeshSuiteNativeUE\MeshSuiteNativeUE.uproject'
$output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory)
New-Item -ItemType Directory -Path $output -Force | Out-Null
$stage = Join-Path $output 'stage'
$cooked = Join-Path $output "cooked\$cookPlatform"
if ((Test-Path -LiteralPath $stage) -or (Test-Path -LiteralPath $cooked)) {
    throw "Use a new output directory for this build: $output"
}
$log = Join-Path $output 'package.log'
$cache = Join-Path $PSScriptRoot 'MeshSuiteNativeUE\DerivedDataCache'
New-Item -ItemType Directory -Path $cache -Force | Out-Null
$uatArgs = @(
    'BuildCookRun', "-project=$project", '-target=MeshSuiteNativeUE',
    "-platform=$TargetPlatform", '-clientconfig=Development', '-build', '-cook',
    '-map=/Engine/Maps/Entry', "-CookOutputDir=$cooked", '-stage',
    '-pak', '-iostore', "-stagingdirectory=$stage",
    '-AdditionalCookerOptions=-SkipZenStore -ddc=InstalledNoZenLocalFallback',
    '-unattended', '-nop4', '-utf8output'
)
$previousCache = ${env:UE-LocalDataCachePath}
$previousLinuxSdk = $env:LINUX_MULTIARCH_ROOT
try {
    ${env:UE-LocalDataCachePath} = $cache
    if ($TargetPlatform -eq 'Linux' -and -not $previousLinuxSdk) {
        foreach ($scope in @('User', 'Machine')) {
            $registeredSdk = [Environment]::GetEnvironmentVariable('LINUX_MULTIARCH_ROOT', $scope)
            if ($registeredSdk) {
                $env:LINUX_MULTIARCH_ROOT = $registeredSdk
                break
            }
        }
    }
    & $uat @uatArgs 2>&1 | Tee-Object -FilePath $log
    $uatExitCode = $LASTEXITCODE
} finally {
    ${env:UE-LocalDataCachePath} = $previousCache
    if ($TargetPlatform -eq 'Linux') {
        $env:LINUX_MULTIARCH_ROOT = $previousLinuxSdk
    }
}
if ($uatExitCode -ne 0) {
    throw "UE packaging failed. See $log"
}
$package = Join-Path $stage $cookPlatform
$player = if ($TargetPlatform -eq 'Linux') {
    Join-Path $package 'MeshSuiteNativeUE.sh'
} else {
    Join-Path $package 'MeshSuiteNativeUE\Binaries\Win64\MeshSuiteNativeUE.exe'
}
$container = Join-Path $package "MeshSuiteNativeUE\Content\Paks\MeshSuiteNativeUE-$cookPlatform.utoc"
if (-not (Test-Path -LiteralPath $player -PathType Leaf) -or
    -not (Test-Path -LiteralPath $container -PathType Leaf)) {
    throw "Packaging did not produce the player and cooked content. See $log"
}
Write-Host "Player: $player"
if ($TargetPlatform -eq 'Linux') {
    Write-Host "Linux package directory: $package"
}
