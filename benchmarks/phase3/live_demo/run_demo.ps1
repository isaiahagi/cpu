# Live demo: start Qwen4-35B-A3B on the CPU only, ask it one question in a console window, show live stats in a second window,
# and save real screenshots of both windows while the answer is being written (results\proof\qwen4-live-1.png, -2.png, -3.png).
# The windows are captured with the Windows PrintWindow call (what each window draws), falling back to a screen capture of the window area.
# usage: powershell -File run_demo.ps1 [-Model path] [-Threads 6] [-MaxTokens 320]
param([string]$Model = '', [int]$Threads = 6, [int]$MaxTokens = 320, [int]$Port = 8099)
$ErrorActionPreference = 'Stop'
$root = Split-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) -Parent
$py = Join-Path $root '.venv\Scripts\python.exe'
$srv = Join-Path $root 'tools\llama.cpp-b13024\llama-server.exe'
if (-not $Model) { $Model = Join-Path $root 'models\qwen4\Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf' }
$client = Join-Path $PSScriptRoot 'client.py'
$hud = Join-Path $PSScriptRoot 'hud.ps1'
$out = Join-Path $root 'results\proof'
$state = Join-Path $env:TEMP 'qwen4_demo_state.json'
New-Item -ItemType Directory -Force $out | Out-Null
Remove-Item $state -ErrorAction SilentlyContinue

Add-Type -AssemblyName System.Drawing
Add-Type -ReferencedAssemblies System.Drawing -TypeDefinition @"
using System;
using System.Drawing;
using System.Runtime.InteropServices;
using System.Text;
public static class DemoWin {
  public delegate bool EnumProc(IntPtr h, IntPtr l);
  [DllImport("user32.dll")] public static extern bool EnumWindows(EnumProc cb, IntPtr l);
  [DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern int GetWindowText(IntPtr h, StringBuilder s, int n);
  [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr h);
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
  [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr h, IntPtr hdc, uint flags);
  [DllImport("user32.dll")] public static extern bool MoveWindow(IntPtr h, int x, int y, int w, int hh, bool repaint);
  [DllImport("user32.dll")] public static extern bool SetWindowPos(IntPtr h, IntPtr after, int x, int y, int cx, int cy, uint flags);
  [StructLayout(LayoutKind.Sequential)] public struct RECT { public int Left, Top, Right, Bottom; }
  public static IntPtr Find(string part) {
    IntPtr found = IntPtr.Zero;
    EnumWindows(delegate (IntPtr h, IntPtr l) {
      if (!IsWindowVisible(h)) return true;
      StringBuilder sb = new StringBuilder(300);
      GetWindowText(h, sb, 300);
      if (sb.ToString().Contains(part)) { found = h; return false; }
      return true;
    }, IntPtr.Zero);
    return found;
  }
  public static Rectangle Rect(IntPtr h) { RECT r; GetWindowRect(h, out r); return new Rectangle(r.Left, r.Top, r.Right - r.Left, r.Bottom - r.Top); }
  public static Bitmap Print(IntPtr h) {
    Rectangle r = Rect(h);
    Bitmap bmp = new Bitmap(r.Width, r.Height);
    using (Graphics g = Graphics.FromImage(bmp)) { IntPtr hdc = g.GetHdc(); PrintWindow(h, hdc, 2); g.ReleaseHdc(hdc); }
    return bmp;
  }
  public static Bitmap Screen(IntPtr h) {
    Rectangle r = Rect(h);
    Bitmap bmp = new Bitmap(r.Width, r.Height);
    using (Graphics g = Graphics.FromImage(bmp)) { g.CopyFromScreen(r.Left, r.Top, 0, 0, r.Size); }
    return bmp;
  }
  public static bool IsBlack(Bitmap b) {
    int max = 0;
    for (int i = 1; i < 25; i++) for (int j = 1; j < 25; j++) {
      Color c = b.GetPixel(b.Width * i / 26, b.Height * j / 26);
      max = Math.Max(max, Math.Max(c.R, Math.Max(c.G, c.B)));
    }
    return max < 12;
  }
}
"@

function Get-Shot($h) {
  $b = [DemoWin]::Print($h)
  if ([DemoWin]::IsBlack($b)) { $b.Dispose(); $b = [DemoWin]::Screen($h) }
  return $b
}
function Save-Composite([string]$path) {
  $h1 = [DemoWin]::Find('Qwen4-35B-A3B on CPU'); $h2 = [DemoWin]::Find('LIVE STATS')
  if ($h1 -eq [IntPtr]::Zero -or $h2 -eq [IntPtr]::Zero) { throw 'a demo window was not found' }
  $b1 = Get-Shot $h1; $b2 = Get-Shot $h2
  $m = 14
  $W = $b1.Width + $b2.Width + 3 * $m
  $H = [Math]::Max($b1.Height, $b2.Height) + 2 * $m
  $bmp = New-Object System.Drawing.Bitmap $W, $H
  $g = [System.Drawing.Graphics]::FromImage($bmp)
  $g.Clear([System.Drawing.Color]::FromArgb(22, 22, 26))
  $g.DrawImage($b1, $m, $m)
  $g.DrawImage($b2, 2 * $m + $b1.Width, $m)
  $bmp.Save($path, [System.Drawing.Imaging.ImageFormat]::Png)
  $g.Dispose(); $bmp.Dispose(); $b1.Dispose(); $b2.Dispose()
}
function Read-State { if (Test-Path $state) { try { return (Get-Content $state -Raw | ConvertFrom-Json) } catch { return $null } } return $null }

if (Get-Process LogonUI -ErrorAction SilentlyContinue) { 'NOTE: the lock screen is showing; window capture may fail or be black' }

$sp = $null
try {
# 1. the server (hidden window, CPU-only build, no layers on any graphics chip)
$sp = Start-Process -FilePath $srv -ArgumentList @('-m', $Model, '-t', $Threads, '-c', 4096, '-np', 1, '--port', $Port, '--host', '127.0.0.1', '--no-webui', '-ngl', 0) -WindowStyle Hidden -PassThru -RedirectStandardError (Join-Path $out 'qwen4-live-server.log.txt') -RedirectStandardOutput (Join-Path $out 'qwen4-live-server.out.txt')
"server started, pid $($sp.Id); waiting for it to load the model"
$ok = $false
for ($i = 0; $i -lt 240; $i++) {
  Start-Sleep -Seconds 1
  if ($sp.HasExited) { throw "llama-server exited early (code $($sp.ExitCode)); see qwen4-live-server.log.txt" }
  try { $r = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/health" -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { $ok = $true; break } } catch {}
}
if (-not $ok) { throw 'the server did not become ready in 240 s' }
"server ready after $i s"

# 2. a short warm-up question (not shown): the first tokens after loading are slow while the file is read from the SSD
$wb = @{ messages = @(@{ role = 'user'; content = 'Say hello in five words.' }); max_tokens = 24; stream = $false; chat_template_kwargs = @{ enable_thinking = $false } } | ConvertTo-Json -Depth 5
$null = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/v1/chat/completions" -Method Post -Body $wb -ContentType 'application/json' -TimeoutSec 600
'warm-up done'

# 3. the two windows
Start-Process -FilePath 'conhost.exe' -ArgumentList @('powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $hud, $state, $sp.Id)
Start-Sleep -Seconds 2
Start-Process -FilePath 'conhost.exe' -ArgumentList @($py, '-I', $client, $Port, $state, (Join-Path $out 'qwen4-live'), $MaxTokens)
$h1 = [IntPtr]::Zero; $h2 = [IntPtr]::Zero
for ($i = 0; $i -lt 40; $i++) {
  Start-Sleep -Milliseconds 500
  $h1 = [DemoWin]::Find('Qwen4-35B-A3B on CPU'); $h2 = [DemoWin]::Find('LIVE STATS')
  if ($h1 -ne [IntPtr]::Zero -and $h2 -ne [IntPtr]::Zero) { break }
}
if ($h1 -eq [IntPtr]::Zero -or $h2 -eq [IntPtr]::Zero) { throw 'the demo windows did not appear' }
Start-Sleep -Seconds 2
$r1 = [DemoWin]::Rect($h1)
[void][DemoWin]::MoveWindow($h1, 20, 20, $r1.Width, $r1.Height, $true)
[void][DemoWin]::MoveWindow($h2, 20 + $r1.Width + 14, 20, [DemoWin]::Rect($h2).Width, [DemoWin]::Rect($h2).Height, $true)
[void][DemoWin]::SetWindowPos($h1, [IntPtr](-1), 0, 0, 0, 0, 0x0043)
[void][DemoWin]::SetWindowPos($h2, [IntPtr](-1), 0, 0, 0, 0, 0x0043)
'windows placed; waiting for the answer to start'

# 4. screenshots while it writes
$targets = @(@{ n = 1; tokens = 40 }, @{ n = 2; tokens = 150 })
$t0 = Get-Date
$shot = 0
while (((Get-Date) - $t0).TotalSeconds -lt 600) {
  Start-Sleep -Milliseconds 700
  if ([DemoWin]::Find('Qwen4-35B-A3B on CPU') -eq [IntPtr]::Zero) { throw 'the answer window closed before the answer was finished' }
  if ((Test-Path $state) -and (((Get-Date) - (Get-Item $state).LastWriteTime).TotalSeconds -gt 25)) {
    $st = Read-State
    if (-not $st.done) { Save-Composite (Join-Path $out 'qwen4-live-stalled.png'); throw 'the answer stopped moving for 25 s (see qwen4-live.error.txt and qwen4-live-stalled.png)' }
  }
  $st = Read-State
  if (-not $st) { continue }
  if ($shot -lt $targets.Count -and $st.tokens -ge $targets[$shot].tokens -and -not $st.done) {
    $f = Join-Path $out ("qwen4-live-{0}.png" -f $targets[$shot].n)
    Save-Composite $f
    "screenshot $($targets[$shot].n) saved at $($st.tokens) tokens, $([math]::Round($st.tok_s,1)) tokens/s"
    $shot++
  }
  if ($st.done) { break }
}
Start-Sleep -Seconds 3
Save-Composite (Join-Path $out 'qwen4-live-3.png')
"final screenshot saved; $($st.tokens) tokens, $([math]::Round($st.tok_s,2)) tokens/s"

} finally {
# 5. clean up: close the two windows and stop the server, also when something went wrong
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*live_demo\client.py*' -or $_.CommandLine -like '*live_demo\hud.ps1*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
if ($sp) { Stop-Process -Id $sp.Id -Force -ErrorAction SilentlyContinue }
'cleaned up'
}
