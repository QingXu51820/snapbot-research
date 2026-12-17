using System.Text.Json;

namespace SnapAutoplayLauncher;

internal sealed class PlanEditorForm : Form
{
    private static readonly Color Page = ColorTranslator.FromHtml("#0F172A");
    private static readonly Color Card = ColorTranslator.FromHtml("#1B2336");
    private static readonly Color Field = ColorTranslator.FromHtml("#111827");
    private static readonly Color TextColor = ColorTranslator.FromHtml("#F8FAFC");
    private static readonly Color Muted = ColorTranslator.FromHtml("#94A3B8");
    private static readonly Color Accent = ColorTranslator.FromHtml("#22C55E");
    private static readonly Choice<string>[] GoalCatalog =
    [
        new Choice<string>("完成游戏任务 → 进入下一阶段", "task"),
        new Choice<string>("团队票用完 → 进入下一阶段", "consume_resource"),
        new Choice<string>("完成指定局数 → 进入下一阶段", "matches"),
        new Choice<string>("运行指定时长 → 进入下一阶段", "duration"),
        new Choice<string>("持续运行 → 不自动结束（仅最后阶段）", "continuous"),
    ];

    private readonly IReadOnlyList<Choice<string>> _modes;
    private readonly IReadOnlyList<StrategyOption> _strategies;
    private readonly IReadOnlyList<GameDeckOption> _decks;
    private readonly string _device;
    private readonly List<LauncherPlanStage> _stages;

    private readonly TextBox _planName = new();
    private readonly ListBox _stageList = new();
    private readonly TextBox _label = new();
    private readonly ComboBox _mode = new();
    private readonly ComboBox _goal = new();
    private readonly NumericUpDown _amount = new();
    private readonly ComboBox _scope = new();
    private readonly TextBox _target = new();
    private readonly Label _goalHelp = new();
    private readonly ComboBox _strategyKind = new();
    private readonly ComboBox _strategy = new();
    private readonly Label _strategyKindLabel = new()
    {
        Text = "任务方式",
        ForeColor = ColorTranslator.FromHtml("#CBD5E1"),
        AutoSize = true,
        Margin = new Padding(0, 6, 8, 6),
    };
    private readonly Label _strategyHelp = new()
    {
        ForeColor = ColorTranslator.FromHtml("#FBBF24"),
        AutoSize = true,
        MaximumSize = new Size(430, 0),
        Margin = new Padding(0, 2, 0, 10),
    };
    private readonly ComboBox _deckKind = new();
    private readonly ComboBox _deck = new();
    private readonly CheckBox _refresh = new();
    private readonly Label _refreshNote = new()
    {
        ForeColor = ColorTranslator.FromHtml("#FBBF24"),
        AutoSize = true,
        MaximumSize = new Size(430, 0),
        Margin = new Padding(22, 0, 0, 8),
    };
    private readonly Button _updateStageButton = new();
    private readonly Label _amountLabel = new();
    private readonly Label _scopeLabel = new();
    private readonly Label _targetLabel = new();
    private readonly Label _error = new();
    private bool _loading;
    private string? _lastModeForGoals;
    private string? _lastKindForGoals;

    public LauncherPlanDocument Result { get; private set; }

    public PlanEditorForm(
        LauncherPlanDocument plan,
        IReadOnlyList<Choice<string>> modes,
        IReadOnlyList<StrategyOption> strategies,
        IReadOnlyList<GameDeckOption> decks,
        StrategyOption? currentStrategy,
        GameDeckOption? currentDeck,
        string device)
    {
        _modes = modes;
        _strategies = strategies;
        _decks = decks;
        _device = string.IsNullOrWhiteSpace(device) ? "auto" : device;
        _stages = plan.Stages.Select(stage => stage.Copy()).ToList();
        Result = new LauncherPlanDocument
        {
            Name = string.IsNullOrWhiteSpace(plan.Name)
                ? "我的自动对战计划"
                : plan.Name,
            Stages = _stages,
        };

        Text = "编排自动对战";
        StartPosition = FormStartPosition.CenterParent;
        MinimumSize = new Size(820, 620);
        ClientSize = new Size(980, 700);
        BackColor = Page;
        ForeColor = TextColor;
        Font = new Font("Microsoft YaHei UI", 9F);
        _planName.Text = Result.Name;
        _mode.Items.AddRange(_modes.Cast<object>().ToArray());
        _goal.Items.AddRange(GoalCatalog.Cast<object>().ToArray());
        _goal.DropDownHeight = 190;
        _goal.IntegralHeight = false;
        _scope.Items.AddRange(
        [
            new Choice<string>("任意一项任务", "any"),
            new Choice<string>("当前全部任务", "all"),
            new Choice<string>("指定任务编号", "specific"),
        ]);
        _strategyKind.Items.AddRange(
        [
            new Choice<string>("只按下方模型对战", "model"),
            new Choice<string>("自动接联盟任务并优先做任务", "task"),
        ]);
        _strategy.Items.AddRange(_strategies.Cast<object>().ToArray());
        _deckKind.Items.AddRange(
        [
            new Choice<string>("指定游戏卡组", "fixed"),
            new Choice<string>("自动选卡", "auto"),
        ]);
        _deck.Items.Add(new GameDeckOption(0, "", "", []));
        _deck.Items.AddRange(_decks.Cast<object>().ToArray());
        _amount.Minimum = 1;
        _amount.Maximum = 100000;
        _amount.Value = 1;
        _target.PlaceholderText = "游戏任务编号";
        _goalHelp.ForeColor = ColorTranslator.FromHtml("#FBBF24");
        _goalHelp.AutoSize = true;
        _goalHelp.MaximumSize = new Size(430, 0);
        _goalHelp.Margin = new Padding(0, 2, 0, 10);
        _planName.PlaceholderText = "计划名称";
        _label.PlaceholderText = "例如：完成团队任务";
        foreach (var field in new Control[]
                 {
                     _planName, _label, _amount, _target, _mode, _goal, _scope,
                     _strategyKind, _strategy, _deckKind, _deck,
                 })
        {
            field.BackColor = Field;
            field.ForeColor = TextColor;
        }
        BuildLayout();
        BindEvents();
        LoadPreset(currentStrategy, currentDeck);
        RefreshStageList();
    }

    private void BuildLayout()
    {
        var root = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            Padding = new Padding(18),
            ColumnCount = 2,
            RowCount = 2,
            BackColor = Page,
        };
        root.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 280));
        root.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        root.RowStyles.Add(new RowStyle(SizeType.Absolute, 52));
        root.RowStyles.Add(new RowStyle(SizeType.Percent, 100));

        var nameRow = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            ColumnCount = 2,
            ColumnStyles =
            {
                new ColumnStyle(SizeType.Absolute, 72),
                new ColumnStyle(SizeType.Percent, 100),
            },
        };
        nameRow.Controls.Add(Label("计划名称"), 0, 0);
        _planName.Dock = DockStyle.Fill;
        nameRow.Controls.Add(_planName, 1, 0);
        root.Controls.Add(nameRow, 0, 0);
        root.SetColumnSpan(nameRow, 2);

        var left = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            ColumnCount = 1,
            RowCount = 3,
            BackColor = Card,
            Padding = new Padding(12),
            Margin = new Padding(0, 0, 12, 0),
        };
        left.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        left.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        left.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        left.Controls.Add(Label("按从上到下的顺序执行"), 0, 0);
        _stageList.Dock = DockStyle.Fill;
        _stageList.BackColor = Field;
        _stageList.ForeColor = TextColor;
        _stageList.IntegralHeight = false;
        left.Controls.Add(_stageList, 0, 1);
        var stageButtons = new FlowLayoutPanel
        {
            Dock = DockStyle.Fill,
            AutoSize = true,
            WrapContents = true,
        };
        stageButtons.Controls.Add(Button("移除", RemoveStage));
        stageButtons.Controls.Add(Button("上移", () => MoveStage(-1)));
        stageButtons.Controls.Add(Button("下移", () => MoveStage(1)));
        left.Controls.Add(stageButtons, 0, 2);
        root.Controls.Add(left, 0, 1);

        var editor = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            AutoScroll = true,
            BackColor = Card,
            Padding = new Padding(16),
            ColumnCount = 2,
            RowCount = 0,
        };
        editor.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 120));
        editor.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        var instruction = new Label
        {
            Text = "先填写下方字段。修改不会影响左侧已有的阶段；点“添加”或“更新左侧阶段”后只改窗口内草稿，点“保存计划”才会写入原计划。",
            ForeColor = ColorTranslator.FromHtml("#CBD5E1"),
            AutoSize = true,
            Margin = new Padding(0, 0, 0, 12),
        };
        editor.Controls.Add(instruction, 0, editor.RowCount);
        editor.SetColumnSpan(instruction, 2);
        editor.RowCount++;
        AddEditorRow(editor, "阶段名称", _label);
        AddEditorRow(editor, "模式", _mode);
        AddEditorRow(editor, "本阶段何时结束", _goal);
        AddEditorRow(editor, "结果", _goalHelp);
        AddEditorRow(editor, _amountLabel, _amount);
        AddEditorRow(editor, _scopeLabel, _scope);
        AddEditorRow(editor, _targetLabel, _target);
        AddEditorRow(editor, _strategyKindLabel, _strategyKind);
        AddEditorRow(editor, "出牌模型", _strategy);
        AddEditorRow(editor, "分工", _strategyHelp);
        AddEditorRow(editor, "卡组", _deckKind);
        AddEditorRow(editor, "游戏卡组", _deck);
        _refresh.Text = "在 03:00、11:00、19:00 的对局结束后检查是否重新执行";
        _refresh.AutoSize = true;
        _refresh.ForeColor = TextColor;
        editor.Controls.Add(_refresh, 0, editor.RowCount);
        editor.SetColumnSpan(_refresh, 2);
        editor.RowCount++;
        editor.Controls.Add(_refreshNote, 0, editor.RowCount);
        editor.SetColumnSpan(_refreshNote, 2);
        editor.RowCount++;
        var stageActions = new FlowLayoutPanel
        {
            Dock = DockStyle.Fill,
            AutoSize = true,
            WrapContents = true,
            Margin = new Padding(0, 12, 0, 0),
        };
        var add = Button("添加为新阶段", AddStage);
        add.BackColor = Accent;
        add.ForeColor = ColorTranslator.FromHtml("#052E16");
        add.Font = new Font(Font, FontStyle.Bold);
        _updateStageButton.Text = "更新左侧所选阶段";
        _updateStageButton.AutoSize = true;
        _updateStageButton.BackColor = ColorTranslator.FromHtml("#272F42");
        _updateStageButton.ForeColor = TextColor;
        _updateStageButton.FlatStyle = FlatStyle.Flat;
        _updateStageButton.Padding = new Padding(10, 4, 10, 4);
        _updateStageButton.Margin = new Padding(0, 4, 6, 4);
        _updateStageButton.Click += (_, _) => UpdateStage();
        stageActions.Controls.Add(add);
        stageActions.Controls.Add(_updateStageButton);
        editor.Controls.Add(stageActions, 0, editor.RowCount);
        editor.SetColumnSpan(stageActions, 2);
        editor.RowCount++;
        _error.ForeColor = ColorTranslator.FromHtml("#FCA5A5");
        _error.AutoSize = true;
        _error.MaximumSize = new Size(480, 0);
        editor.Controls.Add(_error, 0, editor.RowCount);
        editor.SetColumnSpan(_error, 2);
        root.Controls.Add(editor, 1, 1);

        var footer = new FlowLayoutPanel
        {
            Dock = DockStyle.Bottom,
            Height = 48,
            FlowDirection = FlowDirection.RightToLeft,
            Padding = new Padding(0, 8, 18, 0),
            BackColor = Page,
        };
        footer.Controls.Add(Button("保存计划", SavePlan));
        footer.Controls.Add(Button("取消", Close));
        Controls.Add(root);
        Controls.Add(footer);
    }

    private static Label Label(string text) => new()
    {
        Text = text,
        ForeColor = ColorTranslator.FromHtml("#CBD5E1"),
        AutoSize = true,
        Margin = new Padding(0, 6, 8, 6),
    };

    private static void AddEditorRow(
        TableLayoutPanel panel,
        string label,
        Control control)
    {
        AddEditorRow(panel, Label(label), control);
    }

    private static void AddEditorRow(
        TableLayoutPanel panel,
        Label label,
        Control control)
    {
        control.Dock = DockStyle.Fill;
        control.Margin = new Padding(0, 3, 0, 3);
        panel.Controls.Add(label, 0, panel.RowCount);
        panel.Controls.Add(control, 1, panel.RowCount);
        panel.RowCount++;
        panel.RowStyles.Add(new RowStyle(SizeType.AutoSize));
    }

    private Button Button(string text, Action action)
    {
        var button = new Button
        {
            Text = text,
            AutoSize = true,
            BackColor = ColorTranslator.FromHtml("#272F42"),
            ForeColor = TextColor,
            FlatStyle = FlatStyle.Flat,
            Padding = new Padding(10, 4, 10, 4),
            Margin = new Padding(0, 4, 6, 4),
        };
        button.Click += (_, _) => action();
        return button;
    }

    private void BindEvents()
    {
        _stageList.SelectedIndexChanged += (_, _) =>
        {
            _updateStageButton.Enabled = _stageList.SelectedIndex >= 0;
            if (_stageList.SelectedIndex >= 0)
            {
                LoadStage(_stages[_stageList.SelectedIndex]);
            }
        };
        foreach (var combo in new[]
                 {
                     _mode, _goal, _scope, _strategyKind, _deckKind,
                 })
        {
            combo.SelectedIndexChanged += (_, _) => UpdateCompatibility();
        }
    }

    private void LoadPreset(
        StrategyOption? strategy,
        GameDeckOption? deck)
    {
        _loading = true;
        _mode.SelectedIndex = FindChoice(_mode, "ai-test");
        _goal.SelectedIndex = FindChoice(_goal, "task");
        _scope.SelectedIndex = FindChoice(_scope, "any");
        _strategyKind.SelectedIndex = FindChoice(_strategyKind, "task");
        if (strategy is not null)
        {
            _strategy.SelectedItem = _strategies.FirstOrDefault(
                item => item.StrategyId == strategy.StrategyId);
        }
        _deckKind.SelectedIndex = FindChoice(_deckKind, "auto");
        if (deck is not null)
        {
            _deck.SelectedItem = _decks.FirstOrDefault(
                item => item.Slot == deck.Slot);
        }
        _loading = false;
        UpdateCompatibility();
    }

    private static int FindChoice(
        ComboBox combo,
        string value) =>
        Math.Max(
            0,
            combo.Items.Cast<Choice<string>>().ToList().FindIndex(
                item => item.Value == value));

    private LauncherPlanStage ReadStage()
    {
        var mode = (_mode.SelectedItem as Choice<string>)?.Value ?? "";
        var goal = (_goal.SelectedItem as Choice<string>)?.Value ?? "";
        var strategyKind =
            (_strategyKind.SelectedItem as Choice<string>)?.Value ?? "model";
        var strategy = _strategy.SelectedItem as StrategyOption;
        var deckKind =
            (_deckKind.SelectedItem as Choice<string>)?.Value ?? "fixed";
        var deck = _deck.SelectedItem as GameDeckOption;
        if (strategy is null)
        {
            throw new InvalidOperationException("请选择一个模型和卡组策略。");
        }
        if (strategyKind == "task"
            && mode == "team-clash")
        {
            throw new InvalidOperationException(
                "团队对决使用自己的任务策略；自动做联盟任务不支持团队对决。");
        }
        if (goal == "task" && strategyKind == "task"
            && mode is not ("ai-test" or "ranked"
                or "conquest-silver" or "conquest-gold"
                or "conquest-infinite"))
        {
            throw new InvalidOperationException(
                "自动做联盟任务目前只支持试炼之地、天梯和征服。");
        }
        if (goal == "task"
            && mode != "team-clash"
            && strategyKind != "task")
        {
            throw new InvalidOperationException(
                "非团队模式的任务目标需要选择“自动做联盟任务”。");
        }
        if (goal == "consume_resource" && mode != "team-clash")
        {
            throw new InvalidOperationException(
                "目前只有团队对决可以按票数判断用完。");
        }
        if (mode == "team-clash"
            || (mode == "ai-test" && strategyKind == "task"))
        {
            deckKind = "auto";
        }
        if (deckKind == "fixed" && (deck?.Slot ?? 0) <= 0)
        {
            throw new InvalidOperationException("请选择游戏卡组。");
        }
        return new LauncherPlanStage
        {
            Id = Guid.NewGuid().ToString("N"),
            Label = string.IsNullOrWhiteSpace(_label.Text)
                ? "未命名阶段"
                : _label.Text.Trim(),
            Mode = mode,
            Goal = new PlanGoal
            {
                Kind = goal,
                Scope = (_scope.SelectedItem as Choice<string>)?.Value ?? "any",
                TargetId = _target.Text.Trim(),
                Resource = "tickets",
                Count = goal == "matches" ? (int)_amount.Value : 1,
                Seconds = goal == "duration"
                    ? checked((int)_amount.Value * 60)
                    : 0,
            },
            Strategy = new PlanStrategy
            {
                Kind = strategyKind,
                ModelId = strategy.ModelId,
                DeckConfig = strategy.DeckPath,
                Checkpoint = strategy.Checkpoint,
                DeckStrategy = strategy.StrategyPath ?? "",
                Device = _device,
                AutoClanBounties = strategyKind == "task",
            },
            Deck = new PlanDeck
            {
                Selection = deckKind,
                GameDeckSlot = deckKind == "auto" ? 0 : deck!.Slot,
            },
            RefreshCheck = _refresh.Checked,
        };
    }

    private string? ValidateStage()
    {
        LauncherPlanStage stage;
        try
        {
            stage = ReadStage();
        }
        catch (Exception exc)
        {
            _error.Text = exc.Message;
            return exc.Message;
        }
        if (stage.Goal.Kind == "task"
            && stage.Goal.Scope == "specific"
            && string.IsNullOrWhiteSpace(stage.Goal.TargetId))
        {
            _error.Text = "指定任务需要填写游戏任务编号。";
            return _error.Text;
        }
        _error.Text = "";
        return null;
    }

    private void AddStage()
    {
        if (ValidateStage() is not null)
        {
            return;
        }
        // ReadStage is cheap; keep the new stage separate from an edited one.
        var created = ReadStage();
        var copy = created.Copy();
        copy.Label = created.Label;
        copy.Mode = created.Mode;
        _stages.Add(copy);
        RefreshStageList(copy.Id);
    }

    private void UpdateStage()
    {
        var index = _stageList.SelectedIndex;
        if (index < 0)
        {
            _error.Text = "请先选择一个阶段。";
            return;
        }
        if (ValidateStage() is not null)
        {
            return;
        }
        var updated = ReadStage();
        if (updated.Goal.Kind == "continuous"
            && index != _stages.Count - 1)
        {
            _error.Text = "持续运行只能放在计划的最后。";
            return;
        }
        updated.Id = _stages[index].Id;
        _stages[index] = updated;
        RefreshStageList(updated.Id);
    }

    private void RemoveStage()
    {
        if (_stageList.SelectedIndex < 0)
        {
            return;
        }
        var index = _stageList.SelectedIndex;
        _stages.RemoveAt(index);
        RefreshStageList();
        if (_stages.Count > 0)
        {
            _stageList.SelectedIndex = Math.Min(index, _stages.Count - 1);
        }
    }

    private void MoveStage(int direction)
    {
        var index = _stageList.SelectedIndex;
        var target = index + direction;
        if (index < 0 || target < 0 || target >= _stages.Count)
        {
            return;
        }
        (_stages[index], _stages[target]) = (_stages[target], _stages[index]);
        RefreshStageList(_stages[target].Id);
    }

    private void RefreshStageList(string? selectedId = null)
    {
        _stageList.Items.Clear();
        foreach (var stage in _stages)
        {
            var mode = _modes.FirstOrDefault(item => item.Value == stage.Mode)?.Text
                ?? stage.Mode;
            _stageList.Items.Add(
                $"{_stageList.Items.Count + 1}. {stage.Label} · {mode}"
                + (stage.RefreshCheck ? " · 定时检查" : ""));
        }
        if (_stages.Count == 0)
        {
            _updateStageButton.Enabled = false;
            return;
        }
        var selected = selectedId is null
            ? -1
            : _stages.FindIndex(stage => stage.Id == selectedId);
        _stageList.SelectedIndex = selected >= 0 ? selected : 0;
    }

    private void LoadStage(LauncherPlanStage stage)
    {
        _loading = true;
        // A previous stage may have filtered these lists for its own mode.
        // Restore the complete catalog before selecting this stage's saved
        // values, otherwise a missing item silently falls back to index zero.
        _goal.Items.Clear();
        _goal.Items.AddRange(GoalCatalog.Cast<object>().ToArray());
        _strategyKind.Items.Clear();
        _strategyKind.Items.AddRange(
        [
            new Choice<string>("只按下方模型对战", "model"),
            new Choice<string>("自动接联盟任务并优先做任务", "task"),
        ]);
        _label.Text = stage.Label;
        _mode.SelectedIndex = Math.Max(
            0,
            _mode.Items.Cast<Choice<string>>().ToList().FindIndex(
                item => item.Value == stage.Mode));
        _goal.SelectedIndex = FindChoice(_goal, stage.Goal.Kind);
        _scope.SelectedIndex = FindChoice(_scope, stage.Goal.Scope);
        _target.Text = stage.Goal.TargetId;
        _amount.Value = stage.Goal.Kind switch
        {
            "duration" => Math.Clamp(stage.Goal.Seconds / 60, 1, 100000),
            "matches" => Math.Clamp(stage.Goal.Count, 1, 100000),
            _ => 1,
        };
        _strategyKind.SelectedIndex = FindChoice(_strategyKind, stage.Strategy.Kind);
        _strategy.SelectedItem = _strategies.FirstOrDefault(
            item => item.ModelId == stage.Strategy.ModelId
                && string.Equals(
                    item.DeckPath,
                    stage.Strategy.DeckConfig,
                    StringComparison.OrdinalIgnoreCase));
        _deckKind.SelectedIndex = FindChoice(_deckKind, stage.Deck.Selection);
        _deck.SelectedItem = _decks.FirstOrDefault(
            item => item.Slot == stage.Deck.GameDeckSlot)
            ?? _deck.Items[0];
        _refresh.Checked = stage.RefreshCheck
            && stage.Goal.Kind is "task" or "consume_resource";
        _lastModeForGoals = stage.Mode;
        _lastKindForGoals = stage.Strategy.Kind;
        _loading = false;
        UpdateCompatibility();
    }

    private void UpdateCompatibility()
    {
        if (_loading)
        {
            return;
        }
        var mode = (_mode.SelectedItem as Choice<string>)?.Value ?? "";
        var requestedGoal =
            (_goal.SelectedItem as Choice<string>)?.Value ?? "matches";
        var requestedKind =
            (_strategyKind.SelectedItem as Choice<string>)?.Value ?? "model";
        var modeChanged = _lastModeForGoals != mode;
        var kindChanged = _lastKindForGoals != requestedKind;
        var taskStrategyAllowed = mode is "ai-test" or "ranked"
            or "conquest-silver" or "conquest-gold" or "conquest-infinite";
        _loading = true;
        _strategyKind.Items.Clear();
        if (taskStrategyAllowed)
        {
            _strategyKind.Items.Add(
                new Choice<string>("只按下方模型对战", "model"));
            _strategyKind.Items.Add(
                new Choice<string>("自动接联盟任务并优先做任务", "task"));
        }
        else
        {
            _strategyKind.Items.Add(
                new Choice<string>("按下方模型对战", "model"));
        }
        _strategyKind.SelectedIndex = FindChoice(
            _strategyKind,
            taskStrategyAllowed ? requestedKind : "model");
        var kind = (_strategyKind.SelectedItem as Choice<string>)?.Value ?? "model";
        var allowedGoals = mode == "team-clash"
            ? new[] { "task", "consume_resource", "matches", "duration", "continuous" }
            : kind == "task"
                ? new[] { "task", "matches", "duration", "continuous" }
                : new[] { "matches", "duration", "continuous" };
        var goalChoices = GoalCatalog
            .Where(item => allowedGoals.Contains(item.Value))
            .ToList();
        _goal.Items.Clear();
        _goal.Items.AddRange(goalChoices.Cast<object>().ToArray());
        var preferredGoal = requestedGoal;
        if (modeChanged || kindChanged)
        {
            preferredGoal = mode == "team-clash" || kind == "task"
                ? "task"
                : "matches";
        }
        _goal.SelectedIndex = FindChoice(
            _goal,
            allowedGoals.Contains(preferredGoal) ? preferredGoal : "matches");
        var goal = (_goal.SelectedItem as Choice<string>)?.Value ?? "matches";
        _lastModeForGoals = mode;
        _lastKindForGoals = kind;
        _loading = false;
        _strategyKindLabel.Visible = _strategyKind.Visible =
            taskStrategyAllowed;
        _strategyHelp.Text = mode == "team-clash"
            ? "团队对决自己决定接哪项任务、领取任务奖励，并选择任务要求的预置卡组；下方模型只负责这一局怎么出牌。"
            : kind == "task"
                ? "上方决定自动接哪些联盟任务、优先推进哪项；下方出牌模型根据手牌、地点和卡组策略决定每回合怎么打。"
                : "不自动接联盟任务；下方出牌模型直接决定每回合怎么打。";
        _goalHelp.Text = goal switch
        {
            "task" =>
                "游戏中的任务真正完成后，本阶段结束并进入下一阶段；打一局不会直接算完成。",
            "consume_resource" =>
                "游戏确认当前票数已经用完，本阶段结束并进入下一阶段。",
            "matches" =>
                "本阶段完成指定局数后，进入下一阶段。",
            "duration" =>
                "本阶段累计实际运行到指定时长后，进入下一阶段；被任务打断期间不计时。",
            "continuous" =>
                "本阶段不会自动完成，只能手动停止。只能放在最后；前面的任务刷新时可暂时打断，完成后回来继续。",
            _ => "",
        };
        _amountLabel.Text = goal == "duration" ? "时长（分钟）" : "对局数";
        _amountLabel.Visible = goal is "matches" or "duration";
        _amount.Visible = _amountLabel.Visible;
        _scopeLabel.Visible = _scope.Visible = goal == "task";
        _targetLabel.Visible = _target.Visible = goal == "task"
            && (_scope.SelectedItem as Choice<string>)?.Value == "specific";
        var canCheckRefresh = goal is "task" or "consume_resource";
        _refresh.Visible = true;
        _refresh.Enabled = canCheckRefresh;
        _refresh.Text = canCheckRefresh
            ? "开启定时检查：在 03:00、11:00、19:00 的对局结束后检查是否重新执行"
            : "定时检查（当前目标不适用）";
        _refreshNote.Text = canCheckRefresh
            ? "检查时间固定为 03:00、11:00、19:00，只能开启或关闭。"
            : "当前目标完成后不会再次出现。把“本阶段何时结束”改为“完成游戏任务”或“团队票用完”，这里的复选框才会启用。";
        if (!_refresh.Enabled)
        {
            _refresh.Checked = false;
        }
        _deckKind.Enabled = mode != "team-clash"
            && !(mode == "ai-test" && kind == "task");
        if (!_deckKind.Enabled)
        {
            _deckKind.SelectedIndex = FindChoice(_deckKind, "auto");
        }
        _deck.Enabled = (_deckKind.SelectedItem as Choice<string>)?.Value == "fixed";
    }

    private void SavePlan()
    {
        if (string.IsNullOrWhiteSpace(_planName.Text))
        {
            _error.Text = "请填写计划名称。";
            return;
        }
        if (_stages.Count == 0)
        {
            _error.Text = "计划至少需要一个阶段。";
            return;
        }
        for (var index = 0; index < _stages.Count; index++)
        {
            if (_stages[index].Goal.Kind == "continuous"
                && index != _stages.Count - 1)
            {
                _error.Text = "持续运行只能放在计划的最后。";
                return;
            }
        }
        Result = new LauncherPlanDocument
        {
            Name = _planName.Text.Trim(),
            Stages = _stages.Select(stage => stage.Copy()).ToList(),
        };
        DialogResult = DialogResult.OK;
        Close();
    }
}
