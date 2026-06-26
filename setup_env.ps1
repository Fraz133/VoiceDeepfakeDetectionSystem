# setup_env.ps1
# Automates setting up a portable Python 3.12.8 environment with TensorFlow

$workingDir = "c:\Users\DELL\Desktop\Voice_Deepfake_Project"
$envDir = Join-Path $workingDir "python_env"
$zipPath = Join-Path $workingDir "python-3.12.8-embed-amd64.zip"
$getPipPath = Join-Path $workingDir "get-pip.py"

Write-Host "Checking if python_env directory already exists..."
if (Test-Path $envDir) {
    Write-Host "python_env directory exists. Removing it to start fresh..."
    Remove-Item -Recurse -Force $envDir
}
New-Item -ItemType Directory -Path $envDir | Out-Null

Write-Host "Downloading Python 3.12.8 embeddable zip..."
Invoke-WebRequest -Uri "https://www.python.org/ftp/python/3.12.8/python-3.12.8-embed-amd64.zip" -OutFile $zipPath

Write-Host "Extracting Python zip to python_env..."
Expand-Archive -Path $zipPath -DestinationPath $envDir -Force

Write-Host "Enabling site packages in python_env..."
$pthFile = Join-Path $envDir "python312._pth"
if (Test-Path $pthFile) {
    (Get-Content $pthFile) -replace '#import site', 'import site' | Set-Content $pthFile
}

Write-Host "Downloading get-pip.py..."
Invoke-WebRequest -Uri "https://bootstrap.pypa.io/get-pip.py" -OutFile $getPipPath

Write-Host "Installing pip..."
& "$envDir\python.exe" $getPipPath --no-warn-script-location

Write-Host "Installing dependencies from requirements.txt..."
& "$envDir\python.exe" -m pip install --no-warn-script-location -r requirements.txt

Write-Host "Installing TensorFlow 2.15.0..."
& "$envDir\python.exe" -m pip install --no-warn-script-location tensorflow==2.15.0

Write-Host "Cleaning up setup files..."
if (Test-Path $zipPath) { Remove-Item -Force $zipPath }
if (Test-Path $getPipPath) { Remove-Item -Force $getPipPath }

Write-Host "Setup Completed successfully! You can run the server using python_env\python.exe main.py"
