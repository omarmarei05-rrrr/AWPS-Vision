# Offline Windows voices (English + Arabic "Hoda"). One JSON line on stdin = [[lang, base64 utf8 text], ...]
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType = WindowsRuntime]
$null = [Windows.Media.SpeechSynthesis.SpeechSynthesisStream, Windows.Media.SpeechSynthesis, ContentType = WindowsRuntime]
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
$asTask = $asTask.MakeGenericMethod([Windows.Media.SpeechSynthesis.SpeechSynthesisStream])
$syn = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
$voices = @{}
foreach ($v in [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices) {
    $k = $v.Language.Substring(0, 2); if (-not $voices[$k]) { $voices[$k] = $v } }
[Console]::Out.WriteLine('ready ' + (($voices.Keys | Sort-Object) -join ','))
while ($null -ne ($line = [Console]::In.ReadLine())) {
    try {
        $n = 0
        foreach ($part in (ConvertFrom-Json $line)) {
            $syn.Voice = $voices[$part[0]]
            $text = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($part[1]))
            $task = $asTask.Invoke($null, @($syn.SynthesizeTextToStreamAsync($text))); $task.Wait()
            $s = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($task.Result)
            $n += $s.Length
            (New-Object System.Media.SoundPlayer $s).PlaySync()
        }
        [Console]::Out.WriteLine("ok $n")
    } catch { [Console]::Out.WriteLine('error ' + $_.Exception.Message) }
}
