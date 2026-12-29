param(
    [Parameter(Mandatory = $true)]
    [string]$SourceRoot,
    [Parameter(Mandatory = $true)]
    [string]$Output
)

$sources = @((Join-Path $SourceRoot 'kernel_device.h'))

$builder = New-Object System.Text.StringBuilder
[void]$builder.AppendLine('#pragma once')
[void]$builder.AppendLine()
[void]$builder.AppendLine('static const char kernel_device_source[] =')

foreach ($source in $sources) {
    foreach ($line in [IO.File]::ReadAllLines($source)) {
        $escaped = $line.Replace('\', '\\').Replace('"', '\"')
        [void]$builder.AppendLine(('"' + $escaped + '\n"'))
    }
}

[void]$builder.AppendLine(';')
$encoding = New-Object System.Text.UTF8Encoding($false)
[IO.File]::WriteAllText($Output, $builder.ToString(), $encoding)
