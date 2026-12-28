using System.Text.Json;
using System.Text.RegularExpressions;

namespace SnapAutoplayLauncher;

internal sealed class CardNameIndexEntry
{
    public string CardDefId { get; init; } = "";
    public string DisplayName { get; init; } = "";
    public string[] Aliases { get; init; } = [];
}

internal sealed class CardNameIndex
{
    private static readonly Regex Ignored =
        new(@"[\s·•:：\-_/()（）]+", RegexOptions.Compiled);
    private readonly IReadOnlyList<CardNameIndexEntry> _entries;

    private CardNameIndex(IReadOnlyList<CardNameIndexEntry> entries)
    {
        _entries = entries;
    }

    public static CardNameIndex Load(string path)
    {
        if (!File.Exists(path))
        {
            return new CardNameIndex([]);
        }
        var entries = JsonSerializer.Deserialize<List<CardNameIndexEntry>>(
            File.ReadAllText(path, System.Text.Encoding.UTF8),
            new JsonSerializerOptions
            {
                PropertyNameCaseInsensitive = true,
                PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
            }) ?? [];
        return new CardNameIndex(entries);
    }

    public IReadOnlyList<CardSuggestion> Search(string query, int limit = 12)
    {
        var wanted = Normalize(query);
        if (wanted.Length == 0)
        {
            return [];
        }
        var results = new List<CardSuggestion>();
        foreach (var entry in _entries)
        {
            var score = 0d;
            foreach (var raw in entry.Aliases)
            {
                var alias = Normalize(raw);
                var current = alias == wanted
                    ? 1d
                    : alias.StartsWith(wanted, StringComparison.Ordinal)
                        ? 0.95d
                        : alias.Contains(wanted, StringComparison.Ordinal)
                            ? 0.90d
                            : Similarity(wanted, alias);
                score = Math.Max(score, current);
            }
            if (score >= 0.55d)
            {
                results.Add(new CardSuggestion
                {
                    CardDefId = entry.CardDefId,
                    DisplayName = entry.DisplayName,
                    Score = Math.Round(score, 3),
                });
            }
        }
        return results
            .OrderByDescending(item => item.Score)
            .ThenBy(item => item.CardDefId, StringComparer.Ordinal)
            .Take(limit)
            .ToList();
    }

    private static string Normalize(string value) =>
        Ignored.Replace(value.Trim(), "").ToLowerInvariant();

    private static double Similarity(string left, string right)
    {
        if (left.Length == 0 || right.Length == 0)
        {
            return 0;
        }
        var previous = Enumerable.Range(0, right.Length + 1).ToArray();
        var current = new int[right.Length + 1];
        for (var i = 1; i <= left.Length; i++)
        {
            current[0] = i;
            for (var j = 1; j <= right.Length; j++)
            {
                var cost = left[i - 1] == right[j - 1] ? 0 : 1;
                current[j] = Math.Min(
                    Math.Min(current[j - 1] + 1, previous[j] + 1),
                    previous[j - 1] + cost);
            }
            (previous, current) = (current, previous);
        }
        return 1d - (double)previous[right.Length]
            / Math.Max(left.Length, right.Length);
    }
}
