# Runs the full 9-question check with the project's venv.
# If GEMINI_API_KEY isn't set in this shell, asks for it with the input hidden,
# so the key is never typed onto the command line or into a file.
# Extra arguments pass through, e.g.:  .\run_check.ps1 --only q3 q9
if (-not $env:GEMINI_API_KEY) {
    $secure = Read-Host "Paste your Gemini API key (input hidden)" -AsSecureString
    $env:GEMINI_API_KEY = [System.Net.NetworkCredential]::new("", $secure).Password
}
& "$PSScriptRoot\.venv\Scripts\python.exe" "$PSScriptRoot\csv_agent\check.py" @args
