param(
    [string]$Name = "geniesim",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Command
)

if (-not $Command -or $Command.Count -eq 0) {
    & docker exec -it -u 1000:1000 -e HOME=/home/isaac-sim -w /workspace $Name bash -l
} else {
    $joined = $Command -join " "
    & docker exec -it -u 1000:1000 -e HOME=/home/isaac-sim -w /workspace $Name bash -lc $joined
}
