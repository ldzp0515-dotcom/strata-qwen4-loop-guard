"""Inert PowerShell text for testing the tool protocol, never executed."""
ROOT = r'Z:\模拟\units'
DEST = r'Z:\模拟\book.md'
LEAVES = ['unit%02d'%i for i in range(1,16)]
UNIT = ROOT + '\\' + LEAVES[2] + '.md'
HEADER = r"[Console]::OutputEncoding=[Text.Encoding]::UTF8; $dir='" + ROOT + "'; "
LIST = "$files=@(" + ','.join(repr(x) for x in LEAVES) + '); '
READ = r'[IO.File]::ReadAllText("$dir\$f.md",[Text.Encoding]::UTF8)'
TALLY = (HEADER + LIST + '$sum=0; foreach($f in $files){ $t=' + READ
         + '; $sum+=$t.Length }; "total: $sum need: 702 diff: $(702-$sum)"')
SHORT = TALLY.replace('$t='+READ+'; $sum+=$t.Length', '$sum+='+READ+'.Length')
DETAIL = (HEADER + r'Get-ChildItem "$dir\*.md" | Sort-Object Name | ForEach-Object { '
          r'$info=[IO.File]::ReadAllText($_.FullName,[Text.Encoding]::UTF8); "{0}: {1}" -f $_.Name, $info.Length }; '
          + SHORT[len(HEADER):])
LOOP = ('$sb=New-Object System.Text.StringBuilder; foreach($f in $files){ $t='+READ
        + r'; [void]$sb.Append($t.TrimEnd("`r","`n")); [void]$sb.Append("`r`n`r`n") }; ')
SAVE = (r"[IO.File]::WriteAllText('"+DEST+r"',$sb.ToString(),(New-Object System.Text.UTF8Encoding $true))")
REPORT = ("; $raw=[IO.File]::ReadAllText('"+DEST+"'); "
          '''"final chars: $($raw.Length) target: 702 $(if($raw.Length -ge 702){'OK'}else{'SHORT by '+(702-$raw.Length)})"''')
BUILD = HEADER + LIST + LOOP + SAVE + REPORT
LONG = (BUILD+"; $lines=Get-Content '"+DEST+'''\' -Encoding UTF8; "lines: $($lines.Count)"; '''
        +r"$lines | Select-String -Pattern '^Unit\d+' | ForEach-Object { $_.Line }")
