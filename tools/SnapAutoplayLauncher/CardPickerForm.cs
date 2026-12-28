namespace SnapAutoplayLauncher;

internal sealed class CardSuggestion
{
    public string CardDefId { get; init; } = "";
    public string DisplayName { get; init; } = "";
    public double Score { get; init; }
    public bool InCurrentShop { get; init; }

    public override string ToString() =>
        $"{DisplayName} · {CardDefId}";
}

internal sealed class CardPickerForm : Form
{
    private readonly ListBox _choices = new();
    private readonly List<CardSuggestion> _items;

    public CardSuggestion? SelectedCard { get; private set; }

    public CardPickerForm(string query, IReadOnlyList<CardSuggestion> items)
    {
        _items = items.ToList();
        Text = $"选择卡牌：{query}";
        StartPosition = FormStartPosition.CenterParent;
        ClientSize = new Size(390, 360);
        MinimumSize = new Size(340, 280);
        BackColor = ColorTranslator.FromHtml("#0F172A");
        ForeColor = ColorTranslator.FromHtml("#F8FAFC");
        Font = new Font("Microsoft YaHei UI", 9F);
        var root = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            Padding = new Padding(14),
            RowCount = 3,
            ColumnCount = 1,
        };
        root.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        root.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        root.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        root.Controls.Add(
            new Label
            {
                Text = items.Count == 1
                    ? $"找到匹配卡牌，请确认“{query}”对应的基础卡："
                    : $"找到多个可能结果，请选择“{query}”对应的基础卡：",
                AutoSize = true,
                Margin = new Padding(0, 0, 0, 8),
            });
        _choices.Dock = DockStyle.Fill;
        _choices.BackColor = ColorTranslator.FromHtml("#111827");
        _choices.ForeColor = ForeColor;
        foreach (var item in _items)
        {
            _choices.Items.Add(
                $"{item.DisplayName}  ·  {item.CardDefId}  ({item.Score:0.00})"
                + (item.InCurrentShop ? "  ·  当前在售" : "  ·  等待轮换"));
        }
        _choices.SelectedIndex = 0;
        _choices.DoubleClick += (_, _) => Confirm();
        root.Controls.Add(_choices, 0, 1);
        var buttons = new FlowLayoutPanel
        {
            Dock = DockStyle.Fill,
            FlowDirection = FlowDirection.RightToLeft,
            AutoSize = true,
            Margin = new Padding(0, 8, 0, 0),
        };
        var ok = new Button { Text = "添加所选卡牌", AutoSize = true };
        ok.Click += (_, _) => Confirm();
        buttons.Controls.Add(ok);
        root.Controls.Add(buttons, 0, 2);
        Controls.Add(root);
        AcceptButton = ok;
    }

    private void Confirm()
    {
        if (_choices.SelectedIndex < 0 || _choices.SelectedIndex >= _items.Count)
        {
            return;
        }
        SelectedCard = _items[_choices.SelectedIndex];
        DialogResult = DialogResult.OK;
        Close();
    }
}
