using System.Diagnostics;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Windows.Forms;

namespace SnapAutoplayLauncher;

internal static class Program
{
    [STAThread]
    private static void Main()
    {
        Application.SetHighDpiMode(HighDpiMode.PerMonitorV2);
        ApplicationConfiguration.Initialize();
        Application.Run(new MainForm());
    }
}

internal sealed class Choice<T>(string text, T value)
    where T : notnull
{
    public string Text { get; } = text;
    public T Value { get; } = value;

    public override string ToString() => Text;
}

internal sealed class NoWheelComboBox : ComboBox
{
    private const int WmMouseWheel = 0x020A;

    protected override void WndProc(ref Message message)
    {
        if (message.Msg == WmMouseWheel)
        {
            return;
        }
        base.WndProc(ref message);
    }
}

internal sealed class GameDeckOption(
    int slot,
    string name,
    string deckId,
    IReadOnlyList<string> cardDefIds,
    bool selected = false)
{
    public int Slot { get; } = slot;
    public string Name { get; } = name;
    public string DeckId { get; } = deckId;
    public IReadOnlyList<string> CardDefIds { get; } = cardDefIds;
    public bool Selected { get; } = selected;

    public override string ToString()
    {
        if (Slot <= 0)
        {
            return "请选择游戏卡组";
        }
        var current = Selected ? "（当前）" : "";
        return $"{Slot} · {Name}{current}";
    }
}

internal sealed class DeckOption
{
    public string Path { get; init; } = "";
    public string Name { get; init; } = "";
    public string? ModelId { get; init; }
    public IReadOnlyList<string> CardDefIds { get; init; } = [];

    public override string ToString() =>
        ModelId is null ? Name : $"{Name}  ·  {ModelId}";
}

internal sealed class ModelOption
{
    public string Id { get; init; } = "";
    public string? ManifestModelId { get; init; }
    public string? StrategyId { get; init; }
    public string Directory { get; init; } = "";
    public string? PreferredCheckpoint { get; init; }
    public string? DeckPath { get; init; }
    public string? StrategyPath { get; init; }
    public bool? Usable { get; init; }
    public bool IsGeneralist { get; init; }
    public bool? LiveUseAllowed { get; init; }
    public bool? PromotionPassed { get; init; }
    public string? BlockingReason { get; init; }
    public string? PerformanceWarning { get; init; }
    public double? EvaluationWinRate { get; init; }

    public bool ExplicitOverride =>
        Usable == true && PromotionPassed == false;

    public string GateLabel => ExplicitOverride
        ? "候选可用"
        : Usable switch
        {
            false => "不可用",
            true when PromotionPassed == true => "已晋级",
            true => "候选可用",
            null => "无清单",
        };

    public override string ToString()
    {
        var winRate = EvaluationWinRate is null
            ? ""
            : $"  ·  {EvaluationWinRate.Value:P0}";
        return $"{Id}  ·  {GateLabel}{winRate}";
    }
}

internal sealed class StrategyOption
{
    public string? DisplayText { get; init; }
    public string Name { get; init; } = "";
    public string StrategyId { get; init; } = "";
    public string DeckPath { get; init; } = "";
    public string? StrategyPath { get; init; }
    public IReadOnlyList<string> CardDefIds { get; init; } = [];
    public string ModelId { get; init; } = "";
    public string Checkpoint { get; init; } = "";
    public bool? Usable { get; init; }
    public bool? LiveUseAllowed { get; init; }
    public bool? PromotionPassed { get; init; }
    public string? BlockingReason { get; init; }
    public string? PerformanceWarning { get; init; }
    public double? EvaluationWinRate { get; init; }
    public DateTime LastWriteTime { get; init; }

    public bool ExplicitOverride =>
        Usable == true && PromotionPassed == false;

    public override string ToString() =>
        !string.IsNullOrWhiteSpace(DisplayText)
            ? DisplayText
            : string.IsNullOrWhiteSpace(ModelId)
                ? Name
                : $"{Name}  ·  {ModelId}";
}

internal sealed class TaskDeckBindingSetting
{
    public string Category { get; set; } = "";
    public string StrategyId { get; set; } = "";
    public string DeckPath { get; set; } = "";
    public string ModelId { get; set; } = "";
    public string? CheckpointPath { get; set; }
    public string? StrategyPath { get; set; }
    public int GameDeckSlot { get; set; }
    public string? GameDeckId { get; set; }
    public string? GameDeckName { get; set; }
}

internal sealed class LauncherSettings
{
    public int Version { get; set; } = 1;
    public string LastMode { get; set; } = "ai-test";
    public string LastStrategy { get; set; } = "";
    public bool TaskModeEnabled { get; set; }
    public bool AllowSkillTasks { get; set; }
    public bool AllowActivateTasks { get; set; }
    public List<DesiredCardSetting> DesiredCards { get; set; } = [];
    public Dictionary<string, TaskDeckBindingSetting> TaskBindings { get; set; } =
        new(StringComparer.OrdinalIgnoreCase);
    public LauncherPlanDocument Plan { get; set; } = new();
    public bool UsePlan { get; set; }
}

internal sealed class DesiredCardSetting
{
    public string CardDefId { get; set; } = "";
    public string DisplayName { get; set; } = "";
}

internal sealed class MatchStats
{
    public int Wins { get; set; }
    public int Completed { get; set; }
    public int NetCubes { get; set; }
    public int CubeMatches { get; set; }
    public bool CubeStatsKnown { get; set; }
    public int ProcessedThrough { get; set; }
    public HashSet<string> ProcessedFiles { get; set; } =
        new(StringComparer.OrdinalIgnoreCase);
}

internal sealed class SurfacePanel : Panel
{
    public SurfacePanel()
    {
        DoubleBuffered = true;
        ResizeRedraw = true;
    }
}

internal sealed record ButtonPalette(Color Background, Color Foreground);

internal sealed class MainForm : Form
{
    private static readonly HashSet<string> RetiredStrategyKeys =
        new(StringComparer.OrdinalIgnoreCase)
        {
            "anti-polar-magneto",
            "scorpion-brand-new-day",
            "spectrum-zoo-best",
            "venus-kitty-prior",
            "zabu-front-row",
        };

    private static readonly Color PageBackground = ColorTranslator.FromHtml("#0F172A");
    private static readonly Color HeaderBackground = ColorTranslator.FromHtml("#111827");
    private static readonly Color CardBackground = ColorTranslator.FromHtml("#1B2336");
    private static readonly Color FieldBackground = ColorTranslator.FromHtml("#111827");
    private static readonly Color MutedBackground = ColorTranslator.FromHtml("#272F42");
    private static readonly Color Foreground = ColorTranslator.FromHtml("#F8FAFC");
    private static readonly Color BodyText = ColorTranslator.FromHtml("#CBD5E1");
    private static readonly Color MutedText = ColorTranslator.FromHtml("#94A3B8");
    private static readonly Color Accent = ColorTranslator.FromHtml("#22C55E");
    private static readonly Color Blue = ColorTranslator.FromHtml("#60A5FA");
    private static readonly Color Amber = ColorTranslator.FromHtml("#FBBF24");
    private static readonly Color Danger = ColorTranslator.FromHtml("#EF4444");
    private static readonly Color LogBackground = ColorTranslator.FromHtml("#0B1220");
    private static readonly Color LogText = ColorTranslator.FromHtml("#D7E1F0");

    private readonly Font _titleFont =
        new("Microsoft YaHei UI", 18, FontStyle.Bold, GraphicsUnit.Point);
    private readonly Font _sectionFont =
        new("Microsoft YaHei UI", 10.5f, FontStyle.Bold, GraphicsUnit.Point);
    private readonly Font _bodyFont =
        new("Microsoft YaHei UI", 9f, FontStyle.Regular, GraphicsUnit.Point);
    private readonly Font _smallFont =
        new("Microsoft YaHei UI", 8.25f, FontStyle.Regular, GraphicsUnit.Point);
    private readonly Font _logFont =
        new("Cascadia Mono", 9f, FontStyle.Regular, GraphicsUnit.Point);

    private readonly string? _projectRoot;
    private readonly string _pythonPath;
    private readonly string _runsRoot;
    private readonly string _modelsRoot;
    private readonly string _autoplayRoot;
    private readonly string _stopFile;
    private readonly string _pauseFile;
    private readonly string _launcherSettingsPath;
    private CardNameIndex _cardNameIndex = null!;

    private readonly ComboBox _modeCombo = new();
    private readonly ComboBox _strategyCombo = new();
    private readonly ComboBox _modelCombo = new();
    private readonly ComboBox _checkpointCombo = new();
    private readonly ComboBox _deckCombo = new();
    private readonly ComboBox _deviceCombo = new();
    private readonly NumericUpDown _matchesInput = new();
    private readonly CheckBox _alwaysOnTop = new();
    private readonly CheckBox _claimMissionRewards = new();
    private readonly CheckBox _claimShopRewards = new();
    private readonly CheckBox _claimTokenRewards = new();
    private readonly CheckBox _claimGoldRewards = new();
    private readonly CheckBox _claimLoginRewards = new();
    private readonly TextBox _cardLockNames = new();
    private readonly FlowLayoutPanel _cardChipsPanel = new();
    private readonly ListBox _cardSuggestionList = new();
    private readonly Label _cardSuggestionEmpty = new();
    private readonly CheckBox _autoClanBounties = new();
    private readonly CheckBox _allowSkillTasks = new();
    private readonly CheckBox _allowActivateTasks = new();
    private readonly CheckBox _usePlan = new();
    private readonly Button _editPlanButton = new();
    private readonly Label _planSummaryLabel = new();
    private readonly TableLayoutPanel _taskBindingPanel = new();
    private readonly Dictionary<string, ComboBox> _taskDeckCombos =
        new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, ComboBox> _taskDeckSlots =
        new(StringComparer.OrdinalIgnoreCase);
    private List<GameDeckOption> _gameDeckOptions = [];
    private readonly Button _startButton = new();
    private readonly Button _stopButton = new();
    private readonly Button _pauseButton = new();
    private readonly Button _continueButton = new();
    private readonly Button _claimCollectionRewardsButton = new();
    private readonly Button _claimBattlepassButton = new();
    private readonly Button _refreshButton = new();
    private readonly Button _clearStatsButton = new();
    private readonly RichTextBox _logBox = new();
    private readonly Label _statusLabel = new();
    private readonly Label _winCountLabel = new();
    private readonly Label _winRateLabel = new();
    private readonly Label _netCubeLabel = new();
    private readonly Label _cubeRateLabel = new();
    private readonly Label _runPathLabel = new();
    private readonly ProgressBar _progress = new();
    private readonly ToolTip _toolTip = new();
    private readonly System.Windows.Forms.Timer _statsTimer = new()
    {
        Interval = 1500,
    };
    private readonly System.Windows.Forms.Timer _cardLookupTimer = new()
    {
        Interval = 300,
    };

    private Process? _process;
    private MatchStats _stats = new();
    private string _statsPath = "";
    private bool _statsLoaded;
    private bool _updatingSelection;
    private bool _closing;
    private bool _stopRequested;
    private bool _settingsDirty;
    private string _activeProcessName = "";
    private string? _lastSelectedMode;
    private LauncherSettings _settings = new();

    public MainForm()
    {
        Text = "SNAP 控制台";
        StartPosition = FormStartPosition.CenterScreen;
        AutoScaleMode = AutoScaleMode.Dpi;
        AutoScaleDimensions = new SizeF(96F, 96F);
        var workingArea = Screen.PrimaryScreen?.WorkingArea
            ?? new Rectangle(0, 0, 1280, 800);
        ClientSize = new Size(
            Math.Min(1160, Math.Max(760, workingArea.Width - 64)),
            Math.Min(760, Math.Max(560, workingArea.Height - 64)));
        MinimumSize = new Size(
            Math.Min(900, ClientSize.Width),
            Math.Min(620, ClientSize.Height));
        BackColor = PageBackground;
        ForeColor = Foreground;
        Font = _bodyFont;
        KeyPreview = true;

        _projectRoot = FindProjectRoot();
        _pythonPath = ResolvePythonPath(_projectRoot) ?? "";
        _runsRoot = _projectRoot is null
            ? ""
            : Path.Combine(_projectRoot, "runs");
        _modelsRoot = Path.Combine(_runsRoot, "models");
        _autoplayRoot = Path.Combine(_runsRoot, "autoplay");
        _stopFile = Path.Combine(_runsRoot, "STOP");
        _pauseFile = Path.Combine(_runsRoot, "PAUSE");
        _statsPath = Path.Combine(_runsRoot, "launcher-stats.json");
        _launcherSettingsPath = Path.Combine(
            _runsRoot,
            "launcher-settings.json");
        if (_projectRoot is not null)
        {
            _cardNameIndex = CardNameIndex.Load(
                Path.Combine(_projectRoot, "configs", "card-name-index.json"));
        }

        BuildLayout();
        BindEvents();
        LoadLauncherSettings();
        InitializeMatchStats();
        RefreshOptions();
        UpdateReadiness();

        AppendLog("SNAP 控制台已就绪。", LogKind.Info);
        if (_projectRoot is null)
        {
            AppendLog(
                "未找到项目根目录或 Python。请把程序放在项目内，或设置 "
                    + "SNAP_PROJECT_ROOT 与 SNAP_PYTHON。",
                LogKind.Error);
        }
        else
        {
            AppendLog($"项目目录：{_projectRoot}", LogKind.Info);
            if (!File.Exists(
                    Path.Combine(
                        _projectRoot,
                        "data",
                        "catalog",
                        "CURRENT")))
            {
                AppendLog(
                    "未找到活动卡牌目录 data/catalog；请先运行 "
                        + "catalog-sync，否则新卡牌和完整效果不可用。",
                    LogKind.Warning);
            }
            if (!HasInstalledModelCheckpoint())
            {
                AppendLog(
                    "未找到 runs/models 检查点；模型权重不会随 Git 提交，"
                        + "请安装模型包并放置对应卡组、策略文件。",
                    LogKind.Warning);
            }
        }
    }

    private void BuildLayout()
    {
        var shell = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            BackColor = PageBackground,
            Padding = new Padding(24, 16, 24, 20),
            ColumnCount = 1,
            RowCount = 2,
        };
        shell.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        shell.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        shell.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        shell.Controls.Add(BuildHeader(), 0, 0);
        shell.Controls.Add(BuildBody(), 0, 1);
        Controls.Add(shell);
    }

    private Control BuildHeader()
    {
        var header = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            BackColor = HeaderBackground,
            Margin = new Padding(0, 0, 0, 16),
            Padding = new Padding(20, 12, 20, 12),
            ColumnCount = 2,
            RowCount = 1,
            AutoSize = true,
            MinimumSize = new Size(0, 88),
        };
        header.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        header.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 300));

        var titleStack = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            BackColor = Color.Transparent,
            ColumnCount = 1,
            RowCount = 1,
            Margin = Padding.Empty,
            AutoSize = true,
        };
        titleStack.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        titleStack.Controls.Add(new Label
        {
            Text = "SNAP 控制台",
            AutoSize = true,
            Font = _titleFont,
            ForeColor = Foreground,
            Margin = new Padding(0, 0, 0, 2),
        }, 0, 0);

        var statusStack = new FlowLayoutPanel
        {
            Dock = DockStyle.Fill,
            FlowDirection = FlowDirection.RightToLeft,
            WrapContents = false,
            BackColor = Color.Transparent,
            Padding = new Padding(0, 12, 0, 0),
            Margin = Padding.Empty,
        };
        _statusLabel.AutoSize = true;
        _statusLabel.Padding = new Padding(12, 6, 12, 6);
        _statusLabel.Font = _smallFont;
        _statusLabel.ForeColor = Foreground;
        _statusLabel.BackColor = MutedBackground;
        _statusLabel.Text = "空闲";
        _statusLabel.AccessibleName = "运行状态";
        statusStack.Controls.Add(_statusLabel);

        header.Controls.Add(titleStack, 0, 0);
        header.Controls.Add(statusStack, 1, 0);
        return header;
    }

    private Control BuildBody()
    {
        var body = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            BackColor = PageBackground,
            ColumnCount = 2,
            RowCount = 1,
            Margin = Padding.Empty,
        };
        body.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 38));
        body.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 62));
        body.Controls.Add(BuildConfigurationColumn(), 0, 0);
        body.Controls.Add(BuildLogCard(), 1, 0);
        return body;
    }

    private Control BuildConfigurationColumn()
    {
        var column = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            BackColor = Color.Transparent,
            ColumnCount = 1,
            RowCount = 2,
            Margin = new Padding(0, 0, 16, 0),
        };
        column.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        column.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        column.RowStyles.Add(new RowStyle(SizeType.Absolute, 112));

        var card = new SurfacePanel
        {
            Dock = DockStyle.Fill,
            BackColor = CardBackground,
            BorderStyle = BorderStyle.FixedSingle,
            Padding = new Padding(20, 16, 20, 16),
            AutoScroll = true,
            Margin = Padding.Empty,
        };

        var grid = new TableLayoutPanel
        {
            Dock = DockStyle.Top,
            AutoSize = true,
            BackColor = Color.Transparent,
            ColumnCount = 1,
            RowCount = 0,
            Margin = Padding.Empty,
        };
        grid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));

        AddSectionHeader(grid, "启动配置");
        AddField(grid, "对战模式", _modeCombo, null);
        AddField(grid, "策略", _strategyCombo, null);

        ConfigureComboBox(_modeCombo, "对战模式");
        ConfigureComboBox(_strategyCombo, "策略");

        _matchesInput.Minimum = 0;
        _matchesInput.Maximum = 100000;
        _matchesInput.Value = 0;
        _matchesInput.Width = 150;
        _matchesInput.Height = 32;
        _matchesInput.BackColor = FieldBackground;
        _matchesInput.ForeColor = Foreground;
        _matchesInput.BorderStyle = BorderStyle.FixedSingle;
        _matchesInput.AccessibleName = "对局数量";
        _matchesInput.TextAlign = HorizontalAlignment.Left;

        ConfigureComboBox(_deviceCombo, "计算设备");
        _deviceCombo.Items.AddRange(
        [
            new Choice<string>("自动选择（推荐）", "auto"),
            new Choice<string>("NVIDIA / CUDA", "cuda"),
            new Choice<string>("CPU", "cpu"),
        ]);
        _deviceCombo.SelectedIndex = 0;

        var runSettings = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            AutoSize = true,
            BackColor = Color.Transparent,
            ColumnCount = 2,
            RowCount = 2,
            Margin = new Padding(0, 2, 0, 10),
        };
        runSettings.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 42));
        runSettings.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 58));
        runSettings.Controls.Add(FieldLabel("对局数（0 = 无限）"), 0, 0);
        runSettings.Controls.Add(FieldLabel("计算设备"), 1, 0);
        _matchesInput.Margin = new Padding(0, 4, 8, 0);
        _deviceCombo.Margin = new Padding(8, 4, 0, 0);
        runSettings.Controls.Add(_matchesInput, 0, 1);
        runSettings.Controls.Add(_deviceCombo, 1, 1);
        grid.Controls.Add(runSettings);

        ConfigureCheckBox(_alwaysOnTop, "窗口置顶");
        _alwaysOnTop.AccessibleDescription = "让控制台保持在游戏窗口上方。";
        grid.Controls.Add(_alwaysOnTop);

        AddSectionHeader(grid, "联盟任务");
        ConfigureCheckBox(
            _autoClanBounties,
            "自动接联盟任务并优先做任务");
        _autoClanBounties.AccessibleDescription =
            "保持最多三个联盟任务；每一项完成后领取并补充同类任务。";
        grid.Controls.Add(_autoClanBounties);
        ConfigureCheckBox(
            _allowSkillTasks,
            "允许接取并完成技能任务");
        _allowSkillTasks.AccessibleDescription =
            "默认关闭；关闭时完全不接取技能任务。开启后按与普通任务相同的规则参与选择，不额外提高优先级。";
        grid.Controls.Add(_allowSkillTasks);
        ConfigureCheckBox(
            _allowActivateTasks,
            "允许接取并完成激活任务");
        _allowActivateTasks.AccessibleDescription =
            "默认关闭；关闭时完全不接取激活任务。开启后按与普通任务相同的规则参与选择，不额外提高优先级。";
        grid.Controls.Add(_allowActivateTasks);
        _taskBindingPanel.Dock = DockStyle.Fill;
        _taskBindingPanel.AutoSize = true;
        _taskBindingPanel.BackColor = Color.Transparent;
        _taskBindingPanel.ColumnCount = 3;
        _taskBindingPanel.RowCount = 1;
        _taskBindingPanel.Margin = new Padding(0, 0, 0, 10);
        _taskBindingPanel.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 54));
        _taskBindingPanel.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        _taskBindingPanel.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 165));
        AddTaskBindingRow("destroy", "摧毁");
        AddTaskBindingRow("discard", "弃牌");
        AddTaskBindingRow("move", "移动");
        AddTaskBindingRow("fill", "铺场");
        AddTaskBindingRow("any", "任意");
        grid.Controls.Add(_taskBindingPanel);

        AddSectionHeader(grid, "按阶段执行");
        ConfigureCheckBox(_usePlan, "使用编排计划代替上面的单模式启动配置");
        _usePlan.AccessibleDescription =
            "按顺序运行多个模式；每局结束后再决定继续、切换或检查任务刷新。";
        grid.Controls.Add(_usePlan);
        _planSummaryLabel.ForeColor = MutedText;
        _planSummaryLabel.AutoSize = true;
        _planSummaryLabel.MaximumSize = new Size(470, 0);
        _planSummaryLabel.Margin = new Padding(0, 4, 0, 6);
        _planSummaryLabel.Text = "尚未编排阶段";
        grid.Controls.Add(_planSummaryLabel);
        ConfigureButton(
            _editPlanButton,
            "编辑自动对战计划",
            Blue,
            ColorTranslator.FromHtml("#0F172A"),
            36);
        _editPlanButton.Margin = new Padding(0, 2, 0, 10);
        _editPlanButton.AccessibleDescription =
            "选择每个阶段的模式、目标、策略、卡组和刷新检查。";
        grid.Controls.Add(_editPlanButton);

        AddSectionHeader(grid, "奖励领取");
        ConfigureCheckBox(
            _claimMissionRewards,
            "自动领取任务奖励");
        _claimMissionRewards.Checked = true;
        _claimMissionRewards.AccessibleDescription =
            "每局结束后领取已完成任务和 Weekly Challenge 里程碑奖励。";
        grid.Controls.Add(_claimMissionRewards);

        ConfigureCheckBox(
            _claimShopRewards,
            "自动领取每日商店奖励");
        _claimShopRewards.Checked = true;
        _claimShopRewards.AccessibleDescription =
            "刷新五分钟后，在下一局结束时领取商店蓝点奖励。";
        grid.Controls.Add(_claimShopRewards);

        ConfigureCheckBox(
            _claimTokenRewards,
            "自动领取每日代币奖励");
        _claimTokenRewards.Checked = true;
        _claimTokenRewards.AccessibleDescription =
            "每天 3:05 后，在自动对战启动时或下一局结束时领取免费代币奖励。";
        grid.Controls.Add(_claimTokenRewards);

        ConfigureCheckBox(
            _claimGoldRewards,
            "自动领取每日金块奖励");
        _claimGoldRewards.Checked = true;
        _claimGoldRewards.AccessibleDescription =
            "每天 3:05 后，在自动对战启动时或下一局结束时领取 Gold Pass 的免费金块奖励。";
        grid.Controls.Add(_claimGoldRewards);

        ConfigureCheckBox(
            _claimLoginRewards,
            "自动领取活动登录奖励并关闭活动提示");
        _claimLoginRewards.Checked = true;
        _claimLoginRewards.AccessibleDescription =
            "只识别 LoginBonus 活动奖励面板：领取可领取奖励后关闭该面板；不会关闭普通弹窗。";
        grid.Controls.Add(_claimLoginRewards);
        var cardLockLabel = FieldLabel("输入卡名加入换卡心愿单；自动监视 03:00 / 11:00 / 19:00 轮换");
        grid.Controls.Add(cardLockLabel);
        _cardLockNames.PlaceholderText =
            "输入一张卡名后按 Enter，例如：黑天鹅";
        _cardLockNames.BackColor = FieldBackground;
        _cardLockNames.ForeColor = Foreground;
        _cardLockNames.BorderStyle = BorderStyle.FixedSingle;
        _cardLockNames.Dock = DockStyle.Fill;
        _cardLockNames.Height = 30;
        _cardLockNames.Margin = new Padding(0, 3, 0, 5);
        grid.Controls.Add(_cardLockNames);
        _cardChipsPanel.Dock = DockStyle.Fill;
        _cardChipsPanel.AutoSize = true;
        _cardChipsPanel.AutoSizeMode = AutoSizeMode.GrowAndShrink;
        _cardChipsPanel.WrapContents = true;
        _cardChipsPanel.BackColor = Color.Transparent;
        _cardChipsPanel.Margin = new Padding(0, 2, 0, 6);
        grid.Controls.Add(_cardChipsPanel);
        _cardSuggestionList.Height = 142;
        _cardSuggestionList.Dock = DockStyle.Fill;
        _cardSuggestionList.Visible = false;
        _cardSuggestionList.BackColor = FieldBackground;
        _cardSuggestionList.ForeColor = Foreground;
        _cardSuggestionList.BorderStyle = BorderStyle.FixedSingle;
        _cardSuggestionList.IntegralHeight = false;
        _cardSuggestionList.HorizontalScrollbar = true;
        _cardSuggestionList.Margin = new Padding(0, 0, 0, 6);
        grid.Controls.Add(_cardSuggestionList);
        grid.Controls.SetChildIndex(
            _cardSuggestionList,
            grid.Controls.GetChildIndex(_cardLockNames) + 1);
        _cardSuggestionEmpty.Text = "没有找到相关基础卡";
        _cardSuggestionEmpty.ForeColor = MutedText;
        _cardSuggestionEmpty.Dock = DockStyle.Fill;
        _cardSuggestionEmpty.AutoSize = true;
        _cardSuggestionEmpty.MaximumSize = new Size(300, 0);
        _cardSuggestionEmpty.Visible = false;
        _cardSuggestionEmpty.Margin = new Padding(0, 2, 0, 6);
        grid.Controls.Add(_cardSuggestionEmpty);
        grid.Controls.SetChildIndex(
            _cardSuggestionEmpty,
            grid.Controls.GetChildIndex(_cardSuggestionList) + 1);
        ConfigureButton(
            _claimCollectionRewardsButton,
            "领取收藏树全部奖励",
            Blue,
            ColorTranslator.FromHtml("#0F172A"),
            38);
        _claimCollectionRewardsButton.Margin =
            new Padding(0, 4, 0, 10);
        _claimCollectionRewardsButton.AccessibleDescription =
            "领取收藏等级道路上的可用奖励；获得卡牌或变体后自动关闭展示弹窗。";
        grid.Controls.Add(_claimCollectionRewardsButton);
        ConfigureButton(
            _claimBattlepassButton,
            "领取通行证全部箱子",
            Blue,
            ColorTranslator.FromHtml("#0F172A"),
            38);
        _claimBattlepassButton.Margin = new Padding(0, 2, 0, 10);
        grid.Controls.Add(_claimBattlepassButton);
        grid.Controls.Add(BuildStatsStrip());

        card.Controls.Add(grid);
        column.Controls.Add(card, 0, 0);
        column.Controls.Add(BuildActionBar(), 0, 1);
        return column;
    }

    private Control BuildStatsStrip()
    {
        var strip = new SurfacePanel
        {
            Dock = DockStyle.Fill,
            Height = 104,
            MinimumSize = new Size(0, 104),
            BackColor = FieldBackground,
            Margin = new Padding(0, 2, 0, 10),
            Padding = new Padding(10, 6, 8, 6),
        };
        var layout = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            BackColor = Color.Transparent,
            ColumnCount = 3,
            RowCount = 2,
            Margin = Padding.Empty,
        };
        layout.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 50));
        layout.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 50));
        layout.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 70));
        layout.RowStyles.Add(new RowStyle(SizeType.Percent, 50));
        layout.RowStyles.Add(new RowStyle(SizeType.Percent, 50));

        _winCountLabel.Dock = DockStyle.Fill;
        _winCountLabel.AutoSize = false;
        _winCountLabel.AutoEllipsis = true;
        _winCountLabel.Text = $"胜场{Environment.NewLine}0/0";
        _winCountLabel.TextAlign = ContentAlignment.MiddleLeft;
        _winCountLabel.Font = new Font(
            "Microsoft YaHei UI",
            9f,
            FontStyle.Bold,
            GraphicsUnit.Point);
        _winCountLabel.ForeColor = Foreground;
        _winCountLabel.AccessibleName = "胜场与总场数";

        _winRateLabel.Dock = DockStyle.Fill;
        _winRateLabel.AutoSize = false;
        _winRateLabel.AutoEllipsis = true;
        _winRateLabel.Text = $"胜率{Environment.NewLine}0%";
        _winRateLabel.TextAlign = ContentAlignment.MiddleLeft;
        _winRateLabel.Font = new Font(
            "Microsoft YaHei UI",
            9f,
            FontStyle.Bold,
            GraphicsUnit.Point);
        _winRateLabel.ForeColor = Accent;
        _winRateLabel.AccessibleName = "胜率";

        _netCubeLabel.Dock = DockStyle.Fill;
        _netCubeLabel.AutoSize = false;
        _netCubeLabel.AutoEllipsis = true;
        _netCubeLabel.Text = $"净魔方{Environment.NewLine}0";
        _netCubeLabel.TextAlign = ContentAlignment.MiddleLeft;
        _netCubeLabel.Font = new Font(
            "Microsoft YaHei UI",
            9f,
            FontStyle.Bold,
            GraphicsUnit.Point);
        _netCubeLabel.ForeColor = Foreground;
        _netCubeLabel.AccessibleName = "净魔方";

        _cubeRateLabel.Dock = DockStyle.Fill;
        _cubeRateLabel.Text = $"魔方率{Environment.NewLine}0.00";
        _cubeRateLabel.AutoSize = false;
        _cubeRateLabel.AutoEllipsis = true;
        _cubeRateLabel.TextAlign = ContentAlignment.MiddleLeft;
        _cubeRateLabel.Font = new Font(
            "Microsoft YaHei UI",
            9f,
            FontStyle.Bold,
            GraphicsUnit.Point);
        _cubeRateLabel.ForeColor = Blue;
        _cubeRateLabel.AccessibleName = "每场净魔方";
        _toolTip.SetToolTip(
            _netCubeLabel,
            "获胜局加上本局魔方，失败局扣除本局魔方。");
        _toolTip.SetToolTip(
            _cubeRateLabel,
            "净魔方除以总场数。");

        ConfigureButton(
            _clearStatsButton,
            "清空",
            MutedBackground,
            BodyText,
            30);
        _clearStatsButton.Dock = DockStyle.Fill;
        _clearStatsButton.Margin = new Padding(6, 2, 0, 2);
        _clearStatsButton.AccessibleName = "清空胜场、胜率和魔方统计";

        layout.Controls.Add(_winCountLabel, 0, 0);
        layout.Controls.Add(_winRateLabel, 1, 0);
        layout.Controls.Add(_netCubeLabel, 0, 1);
        layout.Controls.Add(_cubeRateLabel, 1, 1);
        layout.Controls.Add(_clearStatsButton, 2, 0);
        layout.SetRowSpan(_clearStatsButton, 2);
        strip.Controls.Add(layout);
        return strip;
    }

    private Control BuildActionBar()
    {
        var actions = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            BackColor = Color.Transparent,
            ColumnCount = 2,
            RowCount = 2,
            Margin = new Padding(0, 14, 0, 0),
        };
        actions.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 50));
        actions.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 50));
        actions.RowStyles.Add(new RowStyle(SizeType.Percent, 50));
        actions.RowStyles.Add(new RowStyle(SizeType.Percent, 50));

        ConfigureButton(
            _startButton,
            "开始",
            Accent,
            ColorTranslator.FromHtml("#0F172A"));
        ConfigureButton(_stopButton, "停止", Danger, Foreground);
        ConfigureButton(_pauseButton, "暂停", MutedBackground, Foreground);
        ConfigureButton(_continueButton, "继续", ColorTranslator.FromHtml("#1D4ED8"), Foreground);

        _startButton.Margin = new Padding(0, 0, 8, 6);
        _stopButton.Margin = new Padding(8, 0, 0, 6);
        _pauseButton.Margin = new Padding(0, 6, 8, 0);
        _continueButton.Margin = new Padding(8, 6, 0, 0);
        actions.Controls.Add(_startButton, 0, 0);
        actions.Controls.Add(_stopButton, 1, 0);
        actions.Controls.Add(_pauseButton, 0, 1);
        actions.Controls.Add(_continueButton, 1, 1);
        return actions;
    }

    private Control BuildLogCard()
    {
        var card = new SurfacePanel
        {
            Dock = DockStyle.Fill,
            BackColor = CardBackground,
            BorderStyle = BorderStyle.FixedSingle,
            Padding = new Padding(18, 14, 18, 12),
            Margin = Padding.Empty,
        };
        var layout = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            BackColor = Color.Transparent,
            ColumnCount = 1,
            RowCount = 4,
            Margin = Padding.Empty,
        };
        layout.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 46));
        layout.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 20));
        layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 24));

        var logHeader = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            BackColor = Color.Transparent,
            ColumnCount = 2,
            RowCount = 1,
            Margin = Padding.Empty,
        };
        logHeader.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        logHeader.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 90));
        logHeader.Controls.Add(new Label
        {
            Text = "运行日志",
            AutoSize = true,
            Font = _sectionFont,
            ForeColor = Foreground,
            Margin = new Padding(0, 8, 0, 0),
        }, 0, 0);

        ConfigureButton(
            _refreshButton,
            "刷新配置",
            MutedBackground,
            Foreground,
            32);
        _refreshButton.Dock = DockStyle.Fill;
        _refreshButton.Margin = new Padding(8, 2, 0, 6);
        logHeader.Controls.Add(_refreshButton, 1, 0);

        _logBox.Dock = DockStyle.Fill;
        _logBox.ReadOnly = true;
        _logBox.BorderStyle = BorderStyle.None;
        _logBox.BackColor = LogBackground;
        _logBox.ForeColor = LogText;
        _logBox.Font = _logFont;
        _logBox.DetectUrls = false;
        _logBox.HideSelection = false;
        _logBox.WordWrap = false;
        _logBox.ScrollBars = RichTextBoxScrollBars.Both;
        _logBox.AccessibleName = "运行日志";

        _progress.Dock = DockStyle.Fill;
        _progress.Style = ProgressBarStyle.Marquee;
        _progress.MarqueeAnimationSpeed = 24;
        _progress.Visible = false;
        _progress.Margin = new Padding(0, 5, 0, 1);

        _runPathLabel.AutoSize = false;
        _runPathLabel.AutoEllipsis = true;
        _runPathLabel.Dock = DockStyle.Fill;
        _runPathLabel.AutoEllipsis = true;
        _runPathLabel.Font = _smallFont;
        _runPathLabel.ForeColor = MutedText;
        _runPathLabel.TextAlign = ContentAlignment.MiddleLeft;
        _runPathLabel.Text = _projectRoot is null
            ? "未找到项目目录"
            : $"输出目录：{Path.Combine(_projectRoot, "runs", "autoplay")}";

        layout.Controls.Add(logHeader, 0, 0);
        layout.Controls.Add(_logBox, 0, 1);
        layout.Controls.Add(_progress, 0, 2);
        layout.Controls.Add(_runPathLabel, 0, 3);
        card.Controls.Add(layout);
        return card;
    }

    private static Label FieldLabel(string text) => new()
    {
        Text = text,
        Dock = DockStyle.Fill,
        AutoSize = true,
        Font = new Font(
            "Microsoft YaHei UI",
            8.25f,
            FontStyle.Regular,
            GraphicsUnit.Point),
        ForeColor = MutedText,
        Margin = new Padding(0, 2, 0, 0),
    };

    private void AddSectionHeader(TableLayoutPanel grid, string text)
    {
        grid.Controls.Add(new Label
        {
            Text = text,
            AutoSize = true,
            Font = _sectionFont,
            ForeColor = Foreground,
            Margin = new Padding(0, 0, 0, 10),
        });
    }

    private void AddField(
        TableLayoutPanel grid,
        string label,
        Control control,
        string? hint)
    {
        grid.Controls.Add(FieldLabel(label));
        control.Dock = DockStyle.Fill;
        control.Height = 34;
        control.Margin = new Padding(0, 4, 0, hint is null ? 10 : 2);
        grid.Controls.Add(control);
        if (hint is not null)
        {
            grid.Controls.Add(new Label
            {
                Text = hint,
                AutoSize = true,
                Font = _smallFont,
                ForeColor = MutedText,
                Margin = new Padding(0, 0, 0, 10),
            });
        }
    }

    private void AddTaskBindingRow(string category, string label)
    {
        var row = _taskDeckCombos.Count + 1;
        if (_taskDeckCombos.Count == 0)
        {
            _taskBindingPanel.RowCount = 6;
            _taskBindingPanel.Controls.Add(FieldLabel("分类"), 0, 0);
            _taskBindingPanel.Controls.Add(FieldLabel("策略"), 1, 0);
            _taskBindingPanel.Controls.Add(
                FieldLabel("游戏内卡组"),
                2,
                0);
        }

        var categoryLabel = FieldLabel(label);
        categoryLabel.Margin = new Padding(0, 7, 8, 4);
        _taskBindingPanel.Controls.Add(categoryLabel, 0, row);

        var combo = new ComboBox
        {
            Dock = DockStyle.Fill,
            Margin = new Padding(0, 2, 8, 4),
        };
        ConfigureComboBox(combo, $"{label}任务策略");
        combo.SelectedIndexChanged += (_, _) =>
        {
            PopulateGameDeckCombo(category);
            SaveLauncherSettings();
            UpdateReadiness();
        };
        _taskBindingPanel.Controls.Add(combo, 1, row);
        _taskDeckCombos[category] = combo;

        var slot = new NoWheelComboBox
        {
            Dock = DockStyle.Fill,
            Margin = new Padding(0, 2, 0, 4),
            AccessibleName = $"{label}游戏内卡组",
        };
        ConfigureComboBox(slot, $"{label}游戏内卡组");
        _toolTip.SetToolTip(
            slot,
            "顺序为右下角开始，向左再到上一行。启动 SNAP 后点“刷新配置”重新读取。");
        slot.SelectedIndexChanged += (_, _) => SaveLauncherSettings();
        slot.SelectedIndexChanged += (_, _) => UpdateReadiness();
        _taskBindingPanel.Controls.Add(slot, 2, row);
        _taskDeckSlots[category] = slot;
    }

    private void ConfigureComboBox(ComboBox combo, string accessibleName)
    {
        combo.DropDownStyle = ComboBoxStyle.DropDownList;
        combo.FlatStyle = FlatStyle.Flat;
        combo.BackColor = FieldBackground;
        combo.ForeColor = Foreground;
        combo.Font = _bodyFont;
        combo.IntegralHeight = false;
        combo.MaxDropDownItems = 14;
        combo.AccessibleName = accessibleName;
        combo.DrawMode = DrawMode.OwnerDrawFixed;
        combo.ItemHeight = 25;
        combo.DrawItem += DrawComboItem;
    }

    private void ConfigureCheckBox(CheckBox checkBox, string text)
    {
        checkBox.Text = text;
        checkBox.AutoSize = true;
        checkBox.ForeColor = BodyText;
        checkBox.BackColor = Color.Transparent;
        checkBox.Font = _bodyFont;
        checkBox.Margin = new Padding(0, 2, 0, 8);
        checkBox.Cursor = Cursors.Hand;
    }

    private void ConfigureButton(
        Button button,
        string text,
        Color background,
        Color foreground,
        int height = 40)
    {
        button.Text = text;
        button.Height = height;
        button.FlatStyle = FlatStyle.Flat;
        button.FlatAppearance.BorderSize = 0;
        button.FlatAppearance.MouseOverBackColor =
            ControlPaint.Light(background, 0.12f);
        button.FlatAppearance.MouseDownBackColor =
            ControlPaint.Dark(background, 0.10f);
        button.BackColor = background;
        button.ForeColor = foreground;
        button.Font = new Font(
            "Microsoft YaHei UI",
            9f,
            FontStyle.Bold,
            GraphicsUnit.Point);
        button.Cursor = Cursors.Hand;
        button.Margin = Padding.Empty;
        button.Dock = DockStyle.Fill;
        button.Tag = new ButtonPalette(background, foreground);
        button.EnabledChanged += (_, _) => ApplyButtonAppearance(button);
        ApplyButtonAppearance(button);
    }

    private void ApplyButtonAppearance(Button button)
    {
        if (button.Tag is not ButtonPalette palette)
        {
            return;
        }

        button.BackColor = button.Enabled
            ? palette.Background
            : MutedBackground;
        button.ForeColor = button.Enabled
            ? palette.Foreground
            : ColorTranslator.FromHtml("#64748B");
        button.FlatAppearance.MouseOverBackColor = button.Enabled
            ? ControlPaint.Light(palette.Background, 0.12f)
            : MutedBackground;
        button.FlatAppearance.MouseDownBackColor = button.Enabled
            ? ControlPaint.Dark(palette.Background, 0.10f)
            : MutedBackground;
        button.Cursor = button.Enabled ? Cursors.Hand : Cursors.Default;
    }

    private void BindEvents()
    {
        _modeCombo.SelectedIndexChanged += (_, _) =>
        {
            SaveLauncherSettings();
            UpdateReadiness();
            LogClanBountyCompatibilityWarning();
        };
        _strategyCombo.SelectedIndexChanged += (_, _) =>
        {
            SaveLauncherSettings();
            UpdateReadiness();
        };
        _autoClanBounties.CheckedChanged += (_, _) =>
        {
            UpdateTaskBindingVisibility();
            SaveLauncherSettings();
            UpdateReadiness();
            LogClanBountyCompatibilityWarning();
        };
        _alwaysOnTop.CheckedChanged += (_, _) => TopMost = _alwaysOnTop.Checked;
        _startButton.Click += (_, _) => StartRun();
        _stopButton.Click += (_, _) => RequestStop();
        _pauseButton.Click += (_, _) => RequestPause();
        _continueButton.Click += (_, _) => RequestContinue();
        _claimCollectionRewardsButton.Click +=
            (_, _) => StartCollectionRewardClaim();
        _claimBattlepassButton.Click += (_, _) => StartBattlepassClaim();
        _refreshButton.Click += (_, _) => RefreshOptions();
        _clearStatsButton.Click += (_, _) => ClearMatchStats();
        _editPlanButton.Click += (_, _) => EditPlan();
        _cardLockNames.KeyDown += (_, eventArgs) =>
        {
            if (eventArgs.KeyCode == Keys.Enter)
            {
                eventArgs.SuppressKeyPress = true;
                CommitSelectedSuggestion();
            }
        };
        _cardLockNames.TextChanged += (_, _) =>
        {
            _cardLookupTimer.Stop();
            _cardSuggestionList.Visible = false;
            _cardSuggestionEmpty.Visible = false;
            var query = _cardLockNames.Text.Trim();
            var ready = query.Length >= 2
                || query.Any(character => character > 127);
            if (ready && _process is null)
            {
                _cardLookupTimer.Start();
            }
        };
        _cardLookupTimer.Tick += (_, _) =>
        {
            _cardLookupTimer.Stop();
            if (_process is null && _cardLockNames.Text.Trim().Length > 0)
            {
                QueryCardSuggestions();
            }
        };
        _cardSuggestionList.DoubleClick += (_, _) =>
            CommitSelectedSuggestion();
        _usePlan.CheckedChanged += (_, _) =>
        {
            UpdatePlanSummary();
            UpdateReadiness();
        };
        _logBox.KeyDown += (_, e) =>
        {
            if (e.Control && e.KeyCode == Keys.A)
            {
                _logBox.SelectAll();
                e.SuppressKeyPress = true;
            }
        };
        KeyDown += OnFormKeyDown;
        FormClosing += OnFormClosing;
        FormClosed += (_, _) =>
        {
            SaveLauncherSettings();
            _statsTimer.Stop();
            _statsTimer.Dispose();
        };
        _statsTimer.Tick += (_, _) => ScanMatchResults();
        _statsTimer.Start();
        _toolTip.SetToolTip(
            _pauseButton,
            "暂停会在当前对局结束、下一局开始前生效。");
        _toolTip.SetToolTip(
            _stopButton,
            "立即终止当前自动对战任务。F12 也可触发停止。");
    }

    private void OnFormKeyDown(object? sender, KeyEventArgs e)
    {
        if (e.KeyCode == Keys.F5 && _startButton.Enabled)
        {
            StartRun();
            e.SuppressKeyPress = true;
        }
        else if (e.KeyCode == Keys.F12 && _process is not null)
        {
            RequestStop();
            e.SuppressKeyPress = true;
        }
    }

    private void OnFormClosing(object? sender, FormClosingEventArgs e)
    {
        if (_closing)
        {
            return;
        }

        SaveLauncherSettings();
        if (_process is null)
        {
            _closing = true;
            try
            {
                WriteControlFile(
                    _stopFile,
                    "SNAP launcher closed");
                TryDeleteFile(_pauseFile);
            }
            catch (Exception exc)
            {
                AppendLog($"写入停止标记失败：{exc.Message}", LogKind.Error);
            }
            return;
        }

        var answer = MessageBox.Show(
            this,
            "自动对战仍在运行。关闭控制台会请求它在安全点停止。继续关闭吗？",
            "停止并关闭",
            MessageBoxButtons.YesNo,
            MessageBoxIcon.Warning,
            MessageBoxDefaultButton.Button2);
        if (answer != DialogResult.Yes)
        {
            e.Cancel = true;
            return;
        }

        _closing = true;
        RequestStop();
    }

    private void InitializeMatchStats()
    {
        if (_projectRoot is null || !Directory.Exists(_autoplayRoot))
        {
            RefreshStatsLabels();
            return;
        }

        try
        {
            if (File.Exists(_statsPath))
            {
                using var document = JsonDocument.Parse(
                    File.ReadAllText(_statsPath, Encoding.UTF8));
                var root = document.RootElement;
                var cubeStatsKnown =
                    TryReadInt(root, "net_cubes", out var netCubes);
                var cubeMatches = 0;
                if (cubeStatsKnown)
                {
                    cubeStatsKnown = TryReadInt(
                        root,
                        "cube_matches",
                        out cubeMatches);
                }
                _stats = new MatchStats
                {
                    Wins = ReadInt(root, "wins"),
                    Completed = ReadInt(root, "completed"),
                    NetCubes = cubeStatsKnown ? netCubes : 0,
                    CubeMatches = cubeStatsKnown ? cubeMatches : 0,
                    CubeStatsKnown = cubeStatsKnown,
                    ProcessedThrough = ReadInt(
                        root,
                        "processed_through"),
                    ProcessedFiles = ReadStringSet(
                        root,
                        "processed_files"),
                };
                _stats.ProcessedFiles ??= new(
                    StringComparer.OrdinalIgnoreCase);
            }
            else
            {
                _stats = new MatchStats
                {
                    CubeStatsKnown = true,
                    ProcessedThrough = CurrentMaxMatchIndex(),
                    ProcessedFiles = CurrentMatchFileIdentities(),
                };
                SaveMatchStats();
            }
            _statsLoaded = true;
            if (!_stats.CubeStatsKnown
                && RestoreLegacyCubeStats())
            {
                SaveMatchStats();
            }
            ScanMatchResults();
        }
        catch (Exception exc)
        {
            _statsLoaded = false;
            RefreshStatsLabels();
            AppendLog(
                $"读取胜场统计失败：{exc.Message}",
                LogKind.Error);
        }
    }

    private void ScanMatchResults()
    {
        if (!_statsLoaded
            || _projectRoot is null
            || !Directory.Exists(_autoplayRoot))
        {
            return;
        }

        var changed = false;
        try
        {
            var matches = EnumerateMatchFiles()
                .Select(path => (
                    Path: path,
                    Index: MatchFileIndex(path),
                    Identity: MatchFileIdentity(path)))
                .Where(item => !IsProcessedMatch(item.Path, item.Index, item.Identity))
                .OrderBy(item => item.Identity, StringComparer.Ordinal);
            foreach (var match in matches)
            {
                try
                {
                    using var document = JsonDocument.Parse(
                        File.ReadAllText(match.Path, Encoding.UTF8));
                    var root = document.RootElement;
                    if (root.TryGetProperty("ok", out var ok)
                        && ok.ValueKind == JsonValueKind.True)
                    {
                        _stats.Completed++;
                        if (TryReadInt(root, "winner", out var winner))
                        {
                            if (winner == 0)
                            {
                                _stats.Wins++;
                            }
                            if ((winner == 0 || winner == 1)
                                && TryReadInt(root, "cubes", out var cubes)
                                && cubes >= 0
                                && _stats.CubeStatsKnown)
                            {
                                _stats.NetCubes += winner == 0
                                    ? cubes
                                    : -cubes;
                                _stats.CubeMatches++;
                            }
                        }
                    }
                    _stats.ProcessedFiles.Add(match.Identity);
                    if (IsLegacyTopLevelMatch(match.Path))
                    {
                        _stats.ProcessedThrough = Math.Max(
                            _stats.ProcessedThrough,
                            match.Index);
                    }
                    changed = true;
                }
                catch (JsonException)
                {
                    break;
                }
                catch (IOException)
                {
                    break;
                }
            }

            if (changed)
            {
                SaveMatchStats();
            }
            RefreshStatsLabels();
        }
        catch (Exception exc)
        {
            AppendLog(
                $"更新胜场统计失败：{exc.Message}",
                LogKind.Error);
        }
    }

    private void ClearMatchStats()
    {
        var answer = MessageBox.Show(
            this,
            "清空胜场、胜率和魔方统计吗？历史对局文件不会被删除。",
            "清空统计",
            MessageBoxButtons.YesNo,
            MessageBoxIcon.Question,
            MessageBoxDefaultButton.Button2);
        if (answer != DialogResult.Yes)
        {
            return;
        }

        _stats = new MatchStats
        {
            CubeStatsKnown = true,
            ProcessedThrough = CurrentMaxMatchIndex(),
            ProcessedFiles = CurrentMatchFileIdentities(),
        };
        _statsLoaded = true;
        SaveMatchStats();
        RefreshStatsLabels();
        AppendLog("胜场、胜率与魔方统计已清空。", LogKind.Info);
    }

    private void SaveMatchStats()
    {
        if (_projectRoot is null)
        {
            return;
        }
        Directory.CreateDirectory(_runsRoot);
        var json = JsonSerializer.Serialize(
            new
            {
                wins = _stats.Wins,
                completed = _stats.Completed,
                net_cubes = _stats.CubeStatsKnown
                    ? _stats.NetCubes
                    : (int?)null,
                cube_matches = _stats.CubeStatsKnown
                    ? _stats.CubeMatches
                    : (int?)null,
                processed_through = _stats.ProcessedThrough,
                processed_files = _stats.ProcessedFiles
                    .OrderBy(value => value, StringComparer.Ordinal)
                    .ToArray(),
            },
            new JsonSerializerOptions
            {
                WriteIndented = true,
            });
        File.WriteAllText(
            _statsPath,
            json + Environment.NewLine,
            Encoding.UTF8);
    }

    private void RefreshStatsLabels()
    {
        var rate = _stats.Completed == 0
            ? 0.0
            : 100.0 * _stats.Wins / _stats.Completed;
        _winCountLabel.Text =
            $"胜场{Environment.NewLine}{_stats.Wins}/{_stats.Completed}";
        _winRateLabel.Text =
            $"胜率{Environment.NewLine}{rate:0.0}%";
        if (!_stats.CubeStatsKnown)
        {
            _netCubeLabel.Text =
                $"净魔方{Environment.NewLine}—";
            _cubeRateLabel.Text =
                $"魔方率{Environment.NewLine}—";
            _netCubeLabel.ForeColor = MutedText;
            _cubeRateLabel.ForeColor = MutedText;
            return;
        }

        var cubeRate = _stats.Completed == 0
            ? 0.0
            : (double)_stats.NetCubes / _stats.Completed;
        _netCubeLabel.Text =
            $"净魔方{Environment.NewLine}{Signed(_stats.NetCubes)}";
        _cubeRateLabel.Text =
            $"魔方率{Environment.NewLine}{Signed(cubeRate, "0.00")}";
        _netCubeLabel.ForeColor = _stats.NetCubes switch
        {
            > 0 => Accent,
            < 0 => Danger,
            _ => BodyText,
        };
        _cubeRateLabel.ForeColor = cubeRate switch
        {
            > 0 => Blue,
            < 0 => Danger,
            _ => BodyText,
        };
    }

    private bool RestoreLegacyCubeStats()
    {
        if (_stats.Completed == 0)
        {
            _stats.CubeStatsKnown = true;
            return true;
        }

        var seen = 0;
        var wins = 0;
        var netCubes = 0;
        var cubeMatches = 0;
        try
        {
            var matches = Directory
                .EnumerateFiles(
                    _autoplayRoot,
                    "match-*.json",
                    SearchOption.TopDirectoryOnly)
                .Select(path => (Path: path, Index: MatchFileIndex(path)))
                .Where(item => item.Index > 0
                    && item.Index <= _stats.ProcessedThrough)
                .OrderByDescending(item => item.Index);
            foreach (var match in matches)
            {
                using var document = JsonDocument.Parse(
                    File.ReadAllText(match.Path, Encoding.UTF8));
                var root = document.RootElement;
                if (!root.TryGetProperty("ok", out var ok)
                    || ok.ValueKind != JsonValueKind.True)
                {
                    continue;
                }
                seen++;
                if (TryReadInt(root, "winner", out var winner))
                {
                    if (winner == 0)
                    {
                        wins++;
                    }
                    if ((winner == 0 || winner == 1)
                        && TryReadInt(root, "cubes", out var cubes)
                        && cubes >= 0)
                    {
                        netCubes += winner == 0 ? cubes : -cubes;
                        cubeMatches++;
                    }
                }
                if (seen == _stats.Completed)
                {
                    break;
                }
            }
        }
        catch (Exception)
        {
            return false;
        }

        if (seen != _stats.Completed || wins != _stats.Wins)
        {
            return false;
        }
        _stats.NetCubes = netCubes;
        _stats.CubeMatches = cubeMatches;
        _stats.CubeStatsKnown = true;
        return true;
    }

    private int CurrentMaxMatchIndex()
    {
        if (_projectRoot is null || !Directory.Exists(_autoplayRoot))
        {
            return 0;
        }
        return Directory
            .EnumerateFiles(
                _autoplayRoot,
                "match-*.json",
                SearchOption.TopDirectoryOnly)
            .Select(MatchFileIndex)
            .DefaultIfEmpty(0)
            .Max();
    }

    private bool IsProcessedMatch(
        string path,
        int index,
        string identity)
    {
        if (_stats.ProcessedFiles.Contains(identity))
        {
            return true;
        }
        return IsLegacyTopLevelMatch(path)
            && index > 0
            && index <= _stats.ProcessedThrough;
    }

    private bool IsLegacyTopLevelMatch(string path) =>
        string.Equals(
            Path.GetDirectoryName(Path.GetFullPath(path)),
            Path.GetFullPath(_autoplayRoot),
            StringComparison.OrdinalIgnoreCase);

    private string MatchFileIdentity(string path) =>
        Path.GetRelativePath(_autoplayRoot, path)
            .Replace('\\', '/');

    private HashSet<string> CurrentMatchFileIdentities() =>
        EnumerateMatchFiles()
            .Where(path => !IsLegacyTopLevelMatch(path))
            .Select(MatchFileIdentity)
            .ToHashSet(StringComparer.OrdinalIgnoreCase);

    private IEnumerable<string> EnumerateMatchFiles()
    {
        foreach (var path in Directory.EnumerateFiles(
                     _autoplayRoot,
                     "match-*.json",
                     SearchOption.TopDirectoryOnly))
        {
            yield return path;
        }
        var plansRoot = Path.Combine(_autoplayRoot, "plans");
        foreach (var directoryName in new[] { "current", "runs" })
        {
            var directory = Path.Combine(plansRoot, directoryName);
            if (!Directory.Exists(directory))
            {
                continue;
            }
            foreach (var path in Directory.EnumerateFiles(
                         directory,
                         "match-*.json",
                         SearchOption.AllDirectories))
            {
                yield return path;
            }
        }
    }

    private static HashSet<string> ReadStringSet(
        JsonElement root,
        string name)
    {
        var values = new HashSet<string>(
            StringComparer.OrdinalIgnoreCase);
        if (!root.TryGetProperty(name, out var array)
            || array.ValueKind != JsonValueKind.Array)
        {
            return values;
        }
        foreach (var item in array.EnumerateArray())
        {
            if (item.ValueKind == JsonValueKind.String
                && !string.IsNullOrWhiteSpace(item.GetString()))
            {
                values.Add(item.GetString()!);
            }
        }
        return values;
    }

    private static int MatchFileIndex(string path)
    {
        var stem = Path.GetFileNameWithoutExtension(path);
        return stem.StartsWith(
                "match-",
                StringComparison.OrdinalIgnoreCase)
            && int.TryParse(stem[6..], out var index)
                ? index
                : 0;
    }

    private static int ReadInt(JsonElement root, string name) =>
        root.TryGetProperty(name, out var value)
        && value.TryGetInt32(out var number)
            ? number
            : 0;

    private static bool TryReadInt(
        JsonElement root,
        string name,
        out int number)
    {
        if (root.TryGetProperty(name, out var value)
            && value.ValueKind == JsonValueKind.Number)
        {
            return value.TryGetInt32(out number);
        }
        number = 0;
        return false;
    }

    private static string Signed(int value) =>
        value > 0 ? $"+{value}" : value.ToString();

    private static string Signed(double value, string format) =>
        (value > 0 ? "+" : "") + value.ToString(format);

    private void LoadLauncherSettings()
    {
        if (_projectRoot is null)
        {
            return;
        }

        try
        {
            if (!File.Exists(_launcherSettingsPath))
            {
                UpdateTaskBindingVisibility();
                return;
            }
            _updatingSelection = true;
            var loaded = JsonSerializer.Deserialize<LauncherSettings>(
                File.ReadAllText(_launcherSettingsPath, Encoding.UTF8),
                new JsonSerializerOptions
                {
                    PropertyNameCaseInsensitive = true,
                    PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
                });
            if (loaded is not null)
            {
                _settings = loaded;
            }
            _settings.TaskBindings = new Dictionary<
                string,
                TaskDeckBindingSetting>(
                _settings.TaskBindings ??
                    new Dictionary<string, TaskDeckBindingSetting>(),
                StringComparer.OrdinalIgnoreCase);
            _settings.Plan ??= new LauncherPlanDocument();
            _settings.Plan.Stages ??= [];
            _settings.DesiredCards ??= [];
            foreach (var stage in _settings.Plan.Stages)
            {
                if (stage.Goal.Kind is not ("task" or "consume_resource"))
                {
                    stage.RefreshCheck = false;
                }
            }
            _lastSelectedMode = string.IsNullOrWhiteSpace(
                _settings.LastMode)
                ? "ai-test"
                : _settings.LastMode;
            _autoClanBounties.Checked = _settings.TaskModeEnabled;
            _allowSkillTasks.Checked = _settings.AllowSkillTasks;
            _allowActivateTasks.Checked = _settings.AllowActivateTasks;
            _usePlan.Checked = _settings.UsePlan;
            UpdateTaskBindingVisibility();
            UpdatePlanSummary();
            RefreshCardChips();
        }
        catch (Exception exc)
        {
            AppendLog(
                $"读取启动器设置失败，将使用试炼之地：{exc.Message}",
                LogKind.Warning);
        }
        finally
        {
            _updatingSelection = false;
        }
    }

    private void UpdateTaskBindingVisibility()
    {
        _taskBindingPanel.Visible = _autoClanBounties.Checked;
        _allowSkillTasks.Visible = _autoClanBounties.Checked;
        _allowActivateTasks.Visible = _autoClanBounties.Checked;
    }

    private void SaveLauncherSettings()
    {
        if (_updatingSelection || _projectRoot is null)
        {
            return;
        }

        var mode = (_modeCombo.SelectedItem as Choice<string>)?.Value
            ?? _lastSelectedMode
            ?? "ai-test";
        _lastSelectedMode = mode;
        _settings.Version = 1;
        _settings.LastMode = mode;
        if (_strategyCombo.SelectedItem is StrategyOption selectedStrategy)
        {
            _settings.LastStrategy = selectedStrategy.StrategyId;
        }
        _settings.TaskModeEnabled = _autoClanBounties.Checked;
        _settings.AllowSkillTasks =
            _autoClanBounties.Checked && _allowSkillTasks.Checked;
        _settings.AllowActivateTasks =
            _autoClanBounties.Checked && _allowActivateTasks.Checked;
        _settings.UsePlan = _usePlan.Checked;
        _settings.Plan ??= new LauncherPlanDocument();
        var bindings = new Dictionary<string, TaskDeckBindingSetting>(
            _settings.TaskBindings,
            StringComparer.OrdinalIgnoreCase);
        foreach (var (category, combo) in _taskDeckCombos)
        {
            if (combo.SelectedItem is not StrategyOption strategy)
            {
                continue;
            }
            var deckChoice = _taskDeckSlots[category].SelectedItem
                as GameDeckOption;
            bindings[category] = new TaskDeckBindingSetting
            {
                Category = category,
                StrategyId = strategy.StrategyId,
                DeckPath = strategy.DeckPath,
                ModelId = strategy.ModelId,
                CheckpointPath = strategy.Checkpoint,
                StrategyPath = strategy.StrategyPath,
                GameDeckSlot = deckChoice?.Slot ?? 0,
                GameDeckId = deckChoice?.DeckId,
                GameDeckName = deckChoice?.Name,
            };
        }
        _settings.TaskBindings = bindings;

        try
        {
            Directory.CreateDirectory(_runsRoot);
            var json = JsonSerializer.Serialize(
                _settings,
                new JsonSerializerOptions
                {
                    WriteIndented = true,
                    PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
                });
            var temporaryPath = _launcherSettingsPath + ".tmp";
            File.WriteAllText(
                temporaryPath,
                json + Environment.NewLine,
                Encoding.UTF8);
            File.Move(
                temporaryPath,
                _launcherSettingsPath,
                overwrite: true);
            _settingsDirty = false;
        }
        catch (Exception exc)
        {
            AppendLog(
                $"保存启动器设置失败：{exc.Message}",
                LogKind.Error);
        }
    }

    private void RefreshOptions()
    {
        if (_process is not null)
        {
            return;
        }

        _updatingSelection = true;
        try
        {
            var previousMode =
                (_modeCombo.SelectedItem as Choice<string>)?.Value
                ?? _lastSelectedMode;
            var previousStrategy =
                (_strategyCombo.SelectedItem as StrategyOption)?.StrategyId;
            if (string.IsNullOrWhiteSpace(previousStrategy))
            {
                previousStrategy = _settings.LastStrategy;
            }

            _modeCombo.Items.Clear();
            _modeCombo.Items.AddRange(
            [
                new Choice<string>("试炼之地", "ai-test"),
                new Choice<string>("天梯", "ranked"),
                new Choice<string>("大竞技场", "grand-arena"),
                new Choice<string>("团队对决（自动任务）", "team-clash"),
                new Choice<string>("白银场", "conquest-silver"),
                new Choice<string>("黄金场", "conquest-gold"),
                new Choice<string>("无限场", "conquest-infinite"),
            ]);
            var selectedMode = _modeCombo.Items
                .Cast<Choice<string>>()
                .FirstOrDefault(
                    item => string.Equals(
                        item.Value,
                        previousMode,
                        StringComparison.OrdinalIgnoreCase));
            _modeCombo.SelectedItem = selectedMode ?? _modeCombo.Items[0];

            var decks = LoadDeckOptions();
            var models = LoadModelOptions(decks);
            var strategies = LoadStrategyOptions(decks, models);
            _strategyCombo.Items.Clear();
            _strategyCombo.Items.AddRange(
                strategies.Cast<object>().ToArray());
            if (strategies.Count == 0)
            {
                AppendLog(
                    "没有找到“卡组 + 策略文件 + 模型检查点”完整匹配的策略。",
                    LogKind.Error);
                return;
            }

            var selectedStrategy = strategies.FirstOrDefault(
                strategy => string.Equals(
                    strategy.StrategyId,
                    previousStrategy,
                    StringComparison.OrdinalIgnoreCase));
            selectedStrategy ??= strategies.FirstOrDefault(
                strategy => strategy.Usable != false);
            _strategyCombo.SelectedItem = selectedStrategy ?? strategies[0];
            PopulateTaskDeckCombos(strategies);
            _gameDeckOptions = LoadGameDeckOptions();
            PopulateGameDeckCombos();
            AppendLog(
                _gameDeckOptions.Count > 0
                    ? $"已读取 {_gameDeckOptions.Count} 个游戏内卡组，"
                        + "按右下到左上顺序排列。"
                    : "未能读取游戏内卡组；启动 SNAP 后点击“刷新配置”。",
                _gameDeckOptions.Count > 0
                    ? LogKind.Info
                    : LogKind.Warning);
            AppendLog(
                $"已载入 {_modeCombo.Items.Count} 个模式、"
                + $"{strategies.Count} 个策略；每个策略只绑定最新模型。",
                LogKind.Info);
        }
        catch (Exception exc)
        {
            AppendLog($"刷新配置失败：{exc.Message}", LogKind.Error);
        }
        finally
        {
            _updatingSelection = false;
            UpdateReadiness();
            if (_settingsDirty)
            {
                SaveLauncherSettings();
            }
        }
    }

    private void PopulateTaskDeckCombos(
        IReadOnlyCollection<StrategyOption> strategies)
    {
        foreach (var (category, combo) in _taskDeckCombos)
        {
            combo.Items.Clear();
            combo.Items.AddRange(strategies.Cast<object>().ToArray());
            if (!_settings.TaskBindings.TryGetValue(
                    category,
                    out var saved))
            {
                continue;
            }

            var selected = strategies.FirstOrDefault(
                strategy =>
                    string.Equals(
                        strategy.StrategyId,
                        saved.StrategyId,
                        StringComparison.OrdinalIgnoreCase)
                    && string.Equals(
                        Path.GetFullPath(strategy.DeckPath),
                        Path.GetFullPath(saved.DeckPath),
                        StringComparison.OrdinalIgnoreCase));
            selected ??= strategies.FirstOrDefault(
                strategy => string.Equals(
                    strategy.StrategyId,
                    saved.StrategyId,
                    StringComparison.OrdinalIgnoreCase));
            if (selected is not null)
            {
                combo.SelectedItem = selected;
            }
        }
    }

    private void PopulateGameDeckCombos()
    {
        foreach (var category in _taskDeckSlots.Keys.ToList())
        {
            PopulateGameDeckCombo(category);
        }
    }

    private void PopulateGameDeckCombo(string category)
    {
        var combo = _taskDeckSlots[category];
        combo.Items.Clear();
        combo.Items.Add(new GameDeckOption(0, "", "", []));
        var strategyCombo = _taskDeckCombos[category];
        var selectedStrategy = strategyCombo.SelectedItem as StrategyOption;
        var decks = _gameDeckOptions.ToList();
        if (
            decks.Count == 0
            && _gameDeckOptions.Count == 0
            && _settings.TaskBindings.TryGetValue(category, out var saved)
            && saved.GameDeckSlot > 0)
        {
            decks.Add(new GameDeckOption(
                saved.GameDeckSlot,
                string.IsNullOrWhiteSpace(saved.GameDeckName)
                    ? "已保存卡组"
                    : saved.GameDeckName,
                saved.GameDeckId ?? "",
                selectedStrategy?.CardDefIds ?? []));
        }
        combo.Items.AddRange(decks.Cast<object>().ToArray());

        GameDeckOption? selected = null;
        if (_settings.TaskBindings.TryGetValue(category, out var binding))
        {
            selected = decks.FirstOrDefault(deck =>
                !string.IsNullOrWhiteSpace(binding.GameDeckId)
                && string.Equals(
                    deck.DeckId,
                    binding.GameDeckId,
                    StringComparison.OrdinalIgnoreCase));
            selected ??= decks.FirstOrDefault(deck =>
                deck.Slot == binding.GameDeckSlot);
        }
        selected ??= selectedStrategy is null
            ? decks.FirstOrDefault()
            : decks.FirstOrDefault(deck => DecksMatch(
                deck.CardDefIds,
                selectedStrategy.CardDefIds))
                ?? decks.FirstOrDefault();
        selected ??= combo.Items[0] as GameDeckOption;
        if (
            selected is not null
            && (
                !_settings.TaskBindings.TryGetValue(
                    category,
                    out var existing)
                || existing.GameDeckSlot != selected.Slot
                || !string.Equals(
                    existing.GameDeckId,
                    selected.DeckId,
                    StringComparison.OrdinalIgnoreCase)
            )
        )
        {
            _settingsDirty = true;
        }
        combo.SelectedItem = selected;
    }

    private static bool DecksMatch(
        IReadOnlyList<string> gameDeck,
        IReadOnlyList<string> strategyDeck)
    {
        if (gameDeck.Count != strategyDeck.Count)
        {
            return false;
        }
        return gameDeck
            .Select(value => value.Trim().ToLowerInvariant())
            .Order(StringComparer.Ordinal)
            .SequenceEqual(
                strategyDeck
                    .Select(value => value.Trim().ToLowerInvariant())
                    .Order(StringComparer.Ordinal));
    }

    private List<GameDeckOption> LoadGameDeckOptions()
    {
        try
        {
            using var client = new TcpClient();
            var connected = client.ConnectAsync(
                "127.0.0.1",
                51888).Wait(TimeSpan.FromSeconds(1));
            if (!connected)
            {
                return [];
            }
            using var stream = client.GetStream();
            using var writer = new StreamWriter(
                stream,
                new UTF8Encoding(false),
                leaveOpen: true);
            using var reader = new StreamReader(
                stream,
                Encoding.UTF8,
                leaveOpen: true);
            writer.WriteLine("DECKS");
            writer.Flush();
            var response = reader.ReadLine() ?? "";
            if (!response.StartsWith("OK", StringComparison.Ordinal))
            {
                return [];
            }
            using var document = JsonDocument.Parse(response[2..].Trim());
            if (document.RootElement.ValueKind != JsonValueKind.Array)
            {
                return [];
            }
            return document.RootElement
                .EnumerateArray()
                .Where(item => item.ValueKind == JsonValueKind.Object)
                .Select(item => new GameDeckOption(
                    item.TryGetProperty("slot", out var slot)
                        ? slot.GetInt32()
                        : 0,
                    ReadString(item, "name") ?? "",
                    ReadString(item, "deck_id") ?? "",
                    item.TryGetProperty("cards", out var cards)
                        && cards.ValueKind == JsonValueKind.Array
                        ? cards
                            .EnumerateArray()
                            .Where(value =>
                                value.ValueKind == JsonValueKind.String)
                            .Select(value => value.GetString() ?? "")
                            .Where(value => !string.IsNullOrWhiteSpace(value))
                            .ToList()
                        : [],
                    item.TryGetProperty("selected", out var selected)
                        && selected.ValueKind == JsonValueKind.True))
                .Where(item => item.Slot > 0)
                .ToList();
        }
        catch (Exception)
        {
            return [];
        }
    }

    private List<DeckOption> LoadDeckOptions()
    {
        var result = new List<DeckOption>();
        if (_projectRoot is null || !Directory.Exists(_runsRoot))
        {
            return result;
        }

        foreach (var path in Directory.EnumerateFiles(
                     _runsRoot,
                     "*.json",
                     SearchOption.AllDirectories))
        {
            var fileName = Path.GetFileName(path);
            if (!fileName.Equals(
                    "current-deck.json",
                    StringComparison.OrdinalIgnoreCase)
                && !fileName.Equals(
                    "fixed-deck.json",
                    StringComparison.OrdinalIgnoreCase)
                && !fileName.EndsWith(
                    ".deck.json",
                    StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            try
            {
                using var document = JsonDocument.Parse(
                    File.ReadAllText(path, Encoding.UTF8));
                var root = document.RootElement;
                if (!root.TryGetProperty("card_def_ids", out var cards)
                    || cards.ValueKind != JsonValueKind.Array
                    || cards.GetArrayLength() != 12)
                {
                    continue;
                }
                var cardDefIds = cards
                    .EnumerateArray()
                    .Where(item => item.ValueKind == JsonValueKind.String)
                    .Select(item => item.GetString() ?? "")
                    .Where(item => !string.IsNullOrWhiteSpace(item))
                    .ToList();

                var name =
                    root.TryGetProperty("name", out var nameElement)
                    && nameElement.ValueKind == JsonValueKind.String
                        ? nameElement.GetString()
                        : null;
                var modelId =
                    root.TryGetProperty("model_id", out var modelElement)
                    && modelElement.ValueKind == JsonValueKind.String
                        ? modelElement.GetString()
                        : null;
                result.Add(new DeckOption
                {
                    Path = path,
                    Name = string.IsNullOrWhiteSpace(name)
                        ? Path.GetFileNameWithoutExtension(path)
                        : name,
                    ModelId = modelId,
                    CardDefIds = cardDefIds,
                });
            }
            catch (Exception)
            {
                // Ignore non-deck or partially written JSON files.
            }
        }

        return result
            .GroupBy(
                deck => Path.GetFullPath(deck.Path),
                StringComparer.OrdinalIgnoreCase)
            .Select(group => group.First())
            .OrderBy(deck => deck.ModelId is null)
            .ThenBy(deck => deck.Name, StringComparer.CurrentCulture)
            .ToList();
    }

    private List<ModelOption> LoadModelOptions(
        IReadOnlyCollection<DeckOption> decks)
    {
        var result = new List<ModelOption>();
        if (_projectRoot is null || !Directory.Exists(_modelsRoot))
        {
            return result;
        }

        foreach (var directory in Directory.EnumerateDirectories(_modelsRoot))
        {
            var checkpoints = Directory
                .EnumerateFiles(directory, "*.pt", SearchOption.TopDirectoryOnly)
                .ToList();
            if (checkpoints.Count == 0)
            {
                continue;
            }

            var id = Path.GetFileName(directory);
            var manifestPath = Path.Combine(directory, "model.json");
            string? manifestModelId = null;
            string? manifestStrategyId = null;
            string? preferredCheckpoint = null;
            string? deckPath = null;
            string? strategyPath = null;
            bool? usable = null;
            var isGeneralist = false;
            bool? liveUseAllowed = null;
            bool? promotionPassed = null;
            string? blockingReason = null;
            string? performanceWarning = null;
            double? evaluationWinRate = null;

            if (File.Exists(manifestPath))
            {
                try
                {
                    using var document = JsonDocument.Parse(
                        File.ReadAllText(manifestPath, Encoding.UTF8));
                    var root = document.RootElement;
                    manifestModelId = ReadString(root, "model_id");
                    manifestStrategyId = ReadString(root, "strategy_id");
                    preferredCheckpoint = ResolveProjectPath(
                        ReadString(root, "checkpoint"));
                    if (preferredCheckpoint is null
                        || !File.Exists(preferredCheckpoint))
                    {
                        preferredCheckpoint = ResolveProjectPath(
                            ReadString(root, "best_checkpoint"));
                    }
                    deckPath = ResolveProjectPath(ReadString(root, "deck"));
                    strategyPath = ResolveProjectPath(
                        ReadString(root, "strategy"));
                    if (root.TryGetProperty("usable", out var usableValue)
                        && usableValue.ValueKind is JsonValueKind.True
                            or JsonValueKind.False)
                    {
                        usable = usableValue.GetBoolean();
                    }
                    if (root.TryGetProperty(
                            "live_use_allowed",
                            out var allowed)
                        && allowed.ValueKind is JsonValueKind.True
                            or JsonValueKind.False)
                    {
                        liveUseAllowed = allowed.GetBoolean();
                    }
                    if (root.TryGetProperty(
                            "promotion_passed",
                            out var promoted)
                        && promoted.ValueKind is JsonValueKind.True
                            or JsonValueKind.False)
                    {
                        promotionPassed = promoted.GetBoolean();
                    }
                    blockingReason = ReadString(root, "blocking_reason");
                    performanceWarning = ReadString(
                        root,
                        "performance_warning");
                    if (root.TryGetProperty("policy", out var policy)
                        && policy.ValueKind == JsonValueKind.Object
                        && policy.TryGetProperty(
                            "generalist",
                            out var generalistValue)
                        && generalistValue.ValueKind is JsonValueKind.True
                            or JsonValueKind.False)
                    {
                        isGeneralist = generalistValue.GetBoolean();
                    }
                    if (root.TryGetProperty("training", out var training)
                        && training.TryGetProperty(
                            "eval_win_rate_vs_greedy",
                            out var winRate)
                        && winRate.TryGetDouble(out var value))
                    {
                        evaluationWinRate = value;
                    }
                }
                catch (Exception)
                {
                    blockingReason = "model.json 无法解析";
                }
            }

            var matchingDeck = decks.FirstOrDefault(
                deck => string.Equals(
                    deck.ModelId,
                    id,
                    StringComparison.OrdinalIgnoreCase));
            deckPath ??= matchingDeck?.Path;
            if (deckPath is not null && !File.Exists(deckPath))
            {
                deckPath = matchingDeck?.Path;
            }
            strategyPath ??= FindStrategyPath(deckPath, id);

            if (preferredCheckpoint is null
                || !File.Exists(preferredCheckpoint))
            {
                preferredCheckpoint = OrderCheckpoints(checkpoints).FirstOrDefault();
            }
            usable ??=
                preferredCheckpoint is not null
                && File.Exists(preferredCheckpoint);

            result.Add(new ModelOption
            {
                Id = id,
                ManifestModelId = manifestModelId,
                StrategyId = manifestStrategyId,
                Directory = directory,
                PreferredCheckpoint = preferredCheckpoint,
                DeckPath = deckPath,
                StrategyPath = strategyPath,
                Usable = usable,
                IsGeneralist = isGeneralist,
                LiveUseAllowed = liveUseAllowed,
                PromotionPassed = promotionPassed,
                BlockingReason = blockingReason,
                PerformanceWarning = performanceWarning,
                EvaluationWinRate = evaluationWinRate,
            });
        }

        return result
            .OrderByDescending(
                model => Directory.GetLastWriteTime(model.Directory))
            .ThenBy(model => model.Id, StringComparer.CurrentCulture)
            .ToList();
    }

    private List<StrategyOption> LoadStrategyOptions(
        IReadOnlyCollection<DeckOption> decks,
        IReadOnlyCollection<ModelOption> models)
    {
        var strategies = new List<StrategyOption>();
        foreach (var deck in decks)
        {
            var strategyPath = FindStrategyPath(
                deck.Path,
                deck.ModelId);
            var strategyId = ReadStrategyId(strategyPath)
                ?? deck.ModelId
                ?? Path.GetFileNameWithoutExtension(deck.Path);
            var normalizedStrategyId = NormalizeStrategyKey(strategyId);

            bool MatchesStrategy(ModelOption model)
            {
                var modelKey =
                    model.StrategyId
                    ?? model.ManifestModelId
                    ?? model.Id;
                return string.Equals(
                        modelKey,
                        strategyId,
                        StringComparison.OrdinalIgnoreCase)
                    || string.Equals(
                        NormalizeStrategyKey(modelKey),
                        normalizedStrategyId,
                        StringComparison.OrdinalIgnoreCase);
            }

            ModelOption? ChooseModel(
                IEnumerable<ModelOption> candidates)
            {
                return candidates
                .Where(model =>
                    !string.IsNullOrWhiteSpace(model.PreferredCheckpoint)
                    && File.Exists(model.PreferredCheckpoint))
                .OrderByDescending(model =>
                    deck.ModelId is not null
                    && string.Equals(
                        model.Id,
                        deck.ModelId,
                        StringComparison.OrdinalIgnoreCase))
                .ThenByDescending(model => !model.IsGeneralist)
                .ThenByDescending(model => model.LiveUseAllowed != false)
                .ThenByDescending(model =>
                    Directory.GetLastWriteTime(model.Directory))
                .FirstOrDefault();
            }

            var model = ChooseModel(models.Where(MatchesStrategy));
            if (model is null)
            {
                if (string.Equals(
                        strategyId,
                        "arthur-captain-britain",
                        StringComparison.OrdinalIgnoreCase))
                {
                    var trainingCheckpoint = FindLatestArthurCheckpoint();
                    if (trainingCheckpoint is not null)
                    {
                        strategies.Add(new StrategyOption
                        {
                            DisplayText =
                                "Arthur Captain Britain  ·  当前训练 best.pt",
                            Name = deck.Name,
                            StrategyId = strategyId,
                            DeckPath = deck.Path,
                            StrategyPath = null,
                            CardDefIds = deck.CardDefIds,
                            ModelId = "arthur-captain-britain",
                            Checkpoint = trainingCheckpoint,
                            Usable = true,
                            LiveUseAllowed = true,
                            LastWriteTime =
                                File.GetLastWriteTime(trainingCheckpoint),
                        });
                    }
                }
                continue;
            }

            strategies.Add(new StrategyOption
            {
                Name = deck.Name,
                StrategyId = strategyId,
                DeckPath = deck.Path,
                StrategyPath = strategyPath,
                CardDefIds = deck.CardDefIds,
                ModelId = model.Id,
                Checkpoint = model.PreferredCheckpoint!,
                Usable = model.Usable,
                LiveUseAllowed = model.LiveUseAllowed,
                PromotionPassed = model.PromotionPassed,
                BlockingReason = model.BlockingReason,
                PerformanceWarning = model.PerformanceWarning,
                EvaluationWinRate = model.EvaluationWinRate,
                LastWriteTime =
                    Directory.GetLastWriteTime(model.Directory),
            });
        }

        var result = strategies
            .GroupBy(
                strategy => NormalizeStrategyKey(strategy.StrategyId),
                StringComparer.OrdinalIgnoreCase)
            .Select(group => group
                .OrderBy(strategy =>
                    Path.GetFileName(strategy.DeckPath).Equals(
                        "current-deck.json",
                        StringComparison.OrdinalIgnoreCase))
                .ThenByDescending(strategy => strategy.LastWriteTime)
                .First())
            .Where(strategy =>
                !RetiredStrategyKeys.Contains(
                    NormalizeStrategyKey(strategy.StrategyId)))
            .OrderByDescending(strategy => strategy.LastWriteTime)
            .ThenBy(strategy => strategy.Name, StringComparer.CurrentCulture)
            .ToList();
        var generalist = models
            .Where(model =>
                model.IsGeneralist
                && model.Usable != false
                && model.LiveUseAllowed != false
                && !string.IsNullOrWhiteSpace(model.PreferredCheckpoint)
                && File.Exists(model.PreferredCheckpoint))
            .OrderByDescending(model =>
                Directory.GetLastWriteTime(model.Directory))
            .FirstOrDefault();
        var callerDeck = decks.FirstOrDefault(deck =>
            Path.GetFileName(deck.Path).Equals(
                "current-deck.json",
                StringComparison.OrdinalIgnoreCase))
            ?? decks.FirstOrDefault();
        if (generalist is not null && callerDeck is not null)
        {
            result.Add(new StrategyOption
            {
                DisplayText = $"全卡模型  ·  {generalist.Id}",
                Name = "全卡模型",
                StrategyId = generalist.ManifestModelId ?? generalist.Id,
                DeckPath = callerDeck.Path,
                StrategyPath = null,
                CardDefIds = callerDeck.CardDefIds,
                ModelId = generalist.Id,
                Checkpoint = generalist.PreferredCheckpoint!,
                Usable = generalist.Usable,
                LiveUseAllowed = generalist.LiveUseAllowed,
                PromotionPassed = generalist.PromotionPassed,
                BlockingReason = generalist.BlockingReason,
                PerformanceWarning = generalist.PerformanceWarning,
                EvaluationWinRate = generalist.EvaluationWinRate,
                LastWriteTime =
                    Directory.GetLastWriteTime(generalist.Directory),
            });
        }
        return result
            .OrderByDescending(strategy => strategy.LastWriteTime)
            .ThenBy(strategy => strategy.Name, StringComparer.CurrentCulture)
            .ToList();
    }

    private string? FindLatestArthurCheckpoint()
    {
        if (_projectRoot is null)
        {
            return null;
        }
        var directory = Path.Combine(
            _projectRoot,
            "runs",
            "arthur-captain-britain");
        if (!Directory.Exists(directory))
        {
            return null;
        }
        return Directory
            .EnumerateFiles(directory, "best.pt", SearchOption.AllDirectories)
            .OrderByDescending(File.GetLastWriteTime)
            .FirstOrDefault();
    }

    private string? ReadStrategyId(string? path)
    {
        if (path is null || !File.Exists(path))
        {
            return null;
        }
        try
        {
            using var document = JsonDocument.Parse(
                File.ReadAllText(path, Encoding.UTF8));
            return ReadString(document.RootElement, "deck_id");
        }
        catch (Exception)
        {
            return null;
        }
    }

    private static string NormalizeStrategyKey(string value)
    {
        var normalized = value.Trim().ToLowerInvariant();
        string previous;
        do
        {
            previous = normalized;
            normalized = Regex.Replace(
                normalized,
                @"-(?:v\d+|resume\d+|batch\d+|mixed|ppo|vs-[\w-]+)$",
                "");
        }
        while (normalized != previous);
        return normalized;
    }

    private void ApplyModelSelection()
    {
        if (_updatingSelection)
        {
            return;
        }

        _updatingSelection = true;
        try
        {
            if (_modelCombo.SelectedItem is not ModelOption model)
            {
                _checkpointCombo.Items.Clear();
                UpdateReadiness();
                return;
            }

            var checkpoints = Directory
                .EnumerateFiles(model.Directory, "*.pt")
                .ToList();
            var ordered = OrderCheckpoints(checkpoints);
            _checkpointCombo.Items.Clear();
            _checkpointCombo.Items.AddRange(
                ordered.Cast<object>().ToArray());
            var preferred = model.PreferredCheckpoint;
            _checkpointCombo.SelectedItem =
                preferred is not null && ordered.Contains(preferred)
                    ? preferred
                    : ordered.FirstOrDefault();

            if (model.DeckPath is not null)
            {
                var deck = _deckCombo.Items
                    .Cast<DeckOption>()
                    .FirstOrDefault(
                        item => string.Equals(
                            Path.GetFullPath(item.Path),
                            Path.GetFullPath(model.DeckPath),
                            StringComparison.OrdinalIgnoreCase));
                if (deck is not null)
                {
                    _deckCombo.SelectedItem = deck;
                }
            }
            else
            {
                var matchingDeck = _deckCombo.Items
                    .Cast<DeckOption>()
                    .FirstOrDefault(
                        deck => string.Equals(
                            deck.ModelId,
                            model.Id,
                            StringComparison.OrdinalIgnoreCase));
                if (matchingDeck is not null)
                {
                    _deckCombo.SelectedItem = matchingDeck;
                }
            }

        }
        finally
        {
            _updatingSelection = false;
            UpdateReadiness();
        }
    }

    private void DrawComboItem(object? sender, DrawItemEventArgs e)
    {
        if (sender is not ComboBox combo || e.Index < 0)
        {
            return;
        }

        var selected = (e.State & DrawItemState.Selected) != 0;
        using var background = new SolidBrush(
            selected
                ? ColorTranslator.FromHtml("#1D4ED8")
                : FieldBackground);
        e.Graphics.FillRectangle(background, e.Bounds);
        TextRenderer.DrawText(
            e.Graphics,
            combo.Items[e.Index]?.ToString() ?? "",
            combo.Font,
            Rectangle.Inflate(e.Bounds, -8, 0),
            selected ? Foreground : BodyText,
            TextFormatFlags.Left
                | TextFormatFlags.VerticalCenter
                | TextFormatFlags.EndEllipsis
                | TextFormatFlags.NoPrefix);
        if ((e.State & DrawItemState.Focus) != 0)
        {
            e.DrawFocusRectangle();
        }
    }

    private static bool IsModelReady(ModelOption model) =>
        model.Usable != false
        && !string.IsNullOrWhiteSpace(model.DeckPath)
        && File.Exists(model.DeckPath)
        && !string.IsNullOrWhiteSpace(model.PreferredCheckpoint)
        && File.Exists(model.PreferredCheckpoint);

    private static List<string> OrderCheckpoints(IEnumerable<string> files)
    {
        var rank = new Dictionary<string, int>(
            StringComparer.OrdinalIgnoreCase)
        {
            ["latest.pt"] = 0,
            ["best.pt"] = 1,
        };

        return files
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .OrderBy(path =>
            {
                var name = Path.GetFileName(path);
                return rank.TryGetValue(name, out var value)
                    ? value
                    : 10;
            })
            .ThenByDescending(path =>
            {
                var match = Path.GetFileNameWithoutExtension(path);
                var marker = match.LastIndexOf('-');
                return marker >= 0
                    && int.TryParse(
                        match[(marker + 1)..],
                        out var number)
                        ? number
                        : 0;
            })
            .ThenBy(path => path, StringComparer.OrdinalIgnoreCase)
            .ToList();
    }

    private string? FindStrategyPath(string? deckPath, string? modelId)
    {
        if (_projectRoot is null)
        {
            return null;
        }

        var candidates = new List<(string Path, bool RequireMatchingDeckId)>();
        if (deckPath is not null)
        {
            var stem = deckPath.EndsWith(
                ".deck.json",
                StringComparison.OrdinalIgnoreCase)
                ? deckPath[..^".deck.json".Length]
                : deckPath.EndsWith(
                    "-deck.json",
                    StringComparison.OrdinalIgnoreCase)
                    ? deckPath[..^"-deck.json".Length]
                    : Path.Combine(
                        Path.GetDirectoryName(deckPath) ?? "",
                        Path.GetFileNameWithoutExtension(deckPath));
            candidates.Add((stem + ".strategy.json", false));
        }
        if (!string.IsNullOrWhiteSpace(modelId))
        {
            candidates.Add((
                Path.Combine(_runsRoot, modelId + ".strategy.json"),
                false));
        }
        candidates.Add((
            Path.Combine(_runsRoot, "current-deck.strategy.json"),
            true));

        foreach (var candidate in candidates)
        {
            if (!File.Exists(candidate.Path))
            {
                continue;
            }
            if (string.IsNullOrWhiteSpace(modelId))
            {
                return candidate.Path;
            }
            var strategyDeckId = ReadStrategyId(candidate.Path);
            if (string.IsNullOrWhiteSpace(strategyDeckId))
            {
                if (!candidate.RequireMatchingDeckId)
                {
                    return candidate.Path;
                }
                continue;
            }
            if (string.Equals(
                    NormalizeStrategyKey(strategyDeckId),
                    NormalizeStrategyKey(modelId),
                    StringComparison.OrdinalIgnoreCase))
            {
                return candidate.Path;
            }
        }
        return null;
    }

    private void UpdateReadiness()
    {
        UpdateControlButtons();
    }

    private void EditPlan()
    {
        if (_process is not null)
        {
            return;
        }
        var modes = _modeCombo.Items.Cast<Choice<string>>().ToList();
        var strategies = _strategyCombo.Items.Cast<StrategyOption>().ToList();
        if (modes.Count == 0 || strategies.Count == 0)
        {
            MessageBox.Show(
                this,
                "请先等待模式和策略读取完成，再编辑计划。",
                "编排自动对战",
                MessageBoxButtons.OK,
                MessageBoxIcon.Information);
            return;
        }
        using var editor = new PlanEditorForm(
            _settings.Plan,
            modes,
            strategies,
            _gameDeckOptions,
            _strategyCombo.SelectedItem as StrategyOption,
            _deckCombo.SelectedItem as GameDeckOption,
            (_deviceCombo.SelectedItem as Choice<string>)?.Value ?? "auto");
        if (editor.ShowDialog(this) != DialogResult.OK)
        {
            return;
        }
        _settings.Plan = editor.Result;
        if (_settings.Plan.Stages.Any(
                stage => stage.Strategy.Kind == "task"))
        {
            _autoClanBounties.Checked = true;
            UpdateTaskBindingVisibility();
        }
        _usePlan.Checked = true;
        UpdatePlanSummary();
        SaveLauncherSettings();
        UpdateReadiness();
    }

    private void UpdatePlanSummary()
    {
        var stages = _settings.Plan?.Stages ?? [];
        if (stages.Count == 0)
        {
            _planSummaryLabel.Text = "尚未编排阶段";
            return;
        }
        var checks = stages.Count(stage => stage.RefreshCheck);
        _planSummaryLabel.Text =
            $"{_settings.Plan!.Name}：{stages.Count} 个阶段"
            + (checks > 0
                ? $"；{checks} 个阶段在 03:00、11:00、19:00 检查"
                : "；未开启定时检查");
    }

    private void StartCardLock()
    {
        if (_process is not null)
        {
            MessageBox.Show(
                this,
                "当前有任务正在运行，请先等待或停止它。",
                "锁定 Card 商店",
                MessageBoxButtons.OK,
                MessageBoxIcon.Information);
            return;
        }
        var names = _settings.DesiredCards
            .Select(card => card.CardDefId)
            .Where(value => !string.IsNullOrWhiteSpace(value))
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .ToArray();
        if (names.Length == 0 || _projectRoot is null)
        {
            MessageBox.Show(
                this,
                "请先通过输入框添加至少一张期望锁定的卡牌。",
                "锁定 Card 商店",
                MessageBoxButtons.OK,
                MessageBoxIcon.Information);
            return;
        }
        var startInfo = new ProcessStartInfo
        {
            FileName = _pythonPath,
            WorkingDirectory = _projectRoot,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8,
        };
        startInfo.Environment["PYTHONUTF8"] = "1";
        foreach (var argument in new[]
                 {
                     "-m", "snapbot.cli", "card-lock",
                     "--glossary",
                     Path.Combine(_projectRoot, "configs", "snap-glossary.json"),
                     "--names",
                 }.Concat(names))
        {
            startInfo.ArgumentList.Add(argument);
        }
        try
        {
            var process = new Process
            {
                StartInfo = startInfo,
                EnableRaisingEvents = true,
            };
            process.OutputDataReceived += (_, eventArgs) =>
                QueueProcessLine(eventArgs.Data, false);
            process.ErrorDataReceived += (_, eventArgs) =>
                QueueProcessLine(eventArgs.Data, true);
            process.Exited += (_, _) => QueueProcessExit(process);
            AppendLog($"锁定 Card 商店：{string.Join("、", names)}", LogKind.Info);
            _activeProcessName = "卡牌锁定";
            process.Start();
            _process = process;
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();
            SetRunningState(true);
            SetStatus("锁定卡牌中", Amber);
        }
        catch (Exception exc)
        {
            _activeProcessName = "";
            AppendLog($"启动卡牌锁定失败：{exc.Message}", LogKind.Error);
        }
    }

    private void StartBattlepassClaim()
    {
        if (_process is not null || _projectRoot is null)
        {
            return;
        }
        if (!ConfirmControlFile(
                _stopFile,
                "检测到上次留下的 STOP 文件。清除停止标记并领取通行证箱子吗？")
            || !ConfirmControlFile(
                _pauseFile,
                "检测到 PAUSE 文件。清除暂停标记并领取通行证箱子吗？"))
        {
            return;
        }
        var startInfo = new ProcessStartInfo
        {
            FileName = _pythonPath,
            WorkingDirectory = _projectRoot,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8,
        };
        startInfo.Environment["PYTHONUTF8"] = "1";
        foreach (var argument in new[]
                 {
                     "-m", "snapbot.cli", "claim-battlepass",
                 })
        {
            startInfo.ArgumentList.Add(argument);
        }
        var process = new Process
        {
            StartInfo = startInfo,
            EnableRaisingEvents = true,
        };
        process.OutputDataReceived += (_, eventArgs) =>
            QueueProcessLine(eventArgs.Data, false);
        process.ErrorDataReceived += (_, eventArgs) =>
            QueueProcessLine(eventArgs.Data, true);
        process.Exited += (_, _) => QueueProcessExit(process);
        _activeProcessName = "通行证奖励领取";
        process.Start();
        _process = process;
        process.BeginOutputReadLine();
        process.BeginErrorReadLine();
        SetRunningState(true);
        SetStatus("领取通行证箱子", Amber);
    }

    private void QueryCardSuggestions()
    {
        _cardLookupTimer.Stop();
        if (_process is not null || _projectRoot is null)
        {
            return;
        }
        var query = _cardLockNames.Text.Trim();
        if (string.IsNullOrWhiteSpace(query))
        {
            return;
        }
        var localSuggestions = _cardNameIndex.Search(query);
        if (localSuggestions.Count == 0)
        {
            _cardSuggestionList.Visible = false;
            _cardSuggestionEmpty.Text = "没有找到相关基础卡";
            _cardSuggestionEmpty.Visible = true;
            return;
        }
        _cardSuggestionEmpty.Visible = false;
        _cardSuggestionList.BeginUpdate();
        try
        {
            _cardSuggestionList.Items.Clear();
            foreach (var suggestion in localSuggestions)
            {
                _cardSuggestionList.Items.Add(suggestion);
            }
            _cardSuggestionList.SelectedIndex = 0;
            _cardSuggestionList.Visible = true;
        }
        finally
        {
            _cardSuggestionList.EndUpdate();
        }
        return;
        try
        {
            var startInfo = new ProcessStartInfo
            {
                FileName = _pythonPath,
                WorkingDirectory = _projectRoot,
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                StandardOutputEncoding = Encoding.UTF8,
                StandardErrorEncoding = Encoding.UTF8,
            };
            startInfo.Environment["PYTHONUTF8"] = "1";
            foreach (var argument in new[]
                     {
                         "-m", "snapbot.cli", "card-search",
                         "--glossary",
                         Path.Combine(_projectRoot, "configs", "snap-glossary.json"),
                         "--query", query,
                     })
            {
                startInfo.ArgumentList.Add(argument);
            }
            using var process = Process.Start(startInfo)
                ?? throw new InvalidOperationException("无法启动卡牌查找。");
            var output = process.StandardOutput.ReadToEnd();
            var error = process.StandardError.ReadToEnd();
            process.WaitForExit();
            if (process.ExitCode != 0)
            {
                throw new InvalidOperationException(error.Trim());
            }
            using var document = JsonDocument.Parse(output);
            var suggestions = document.RootElement
                .EnumerateArray()
                .Select(item => new CardSuggestion
                {
                    CardDefId = ReadString(item, "card_def_id") ?? "",
                    DisplayName = ReadString(item, "display_name") ?? "",
                    Score = item.TryGetProperty("score", out var score)
                        ? score.GetDouble()
                        : 0,
                    InCurrentShop =
                        item.TryGetProperty("in_current_shop", out var current)
                        && current.GetBoolean(),
                })
                .Where(item => item.CardDefId.Length > 0)
                .ToList();
            if (suggestions.Count == 0)
            {
                _cardSuggestionList.Visible = false;
                _cardSuggestionEmpty.Visible = true;
                return;
            }
            _cardSuggestionEmpty.Visible = false;
            _cardSuggestionList.Items.Clear();
            foreach (var item in suggestions)
            {
                _cardSuggestionList.Items.Add(item);
            }
            _cardSuggestionList.SelectedIndex = 0;
            _cardSuggestionList.Visible = true;
        }
        catch (Exception exc)
        {
            _cardSuggestionList.Visible = false;
            _cardSuggestionEmpty.Text = $"查找失败：{exc.Message}";
            _cardSuggestionEmpty.Visible = true;
        }
    }

    private void CommitSelectedSuggestion()
    {
        if (!_cardSuggestionList.Visible
            || _cardSuggestionList.SelectedItem is not CardSuggestion selected)
        {
            if (_cardLockNames.Text.Trim().Length > 0)
            {
                QueryCardSuggestions();
            }
            return;
        }
        if (!_settings.DesiredCards.Any(card =>
                string.Equals(
                    card.CardDefId,
                    selected.CardDefId,
                    StringComparison.OrdinalIgnoreCase)))
        {
            _settings.DesiredCards.Add(new DesiredCardSetting
            {
                CardDefId = selected.CardDefId,
                DisplayName = selected.DisplayName,
            });
        }
        _cardSuggestionList.Visible = false;
        _cardSuggestionEmpty.Visible = false;
        _cardLockNames.Clear();
        SaveLauncherSettings();
        RefreshCardChips();
    }

    private void RefreshCardChips()
    {
        _cardChipsPanel.SuspendLayout();
        try
        {
            _cardChipsPanel.Controls.Clear();
            foreach (var card in _settings.DesiredCards)
            {
                var chip = new Panel
                {
                    AutoSize = false,
                    BackColor = ColorTranslator.FromHtml("#1D4ED8"),
                    Margin = new Padding(0, 2, 7, 2),
                    Padding = new Padding(8, 3, 3, 3),
                };
                var label = new Label
                {
                    Text = card.DisplayName == card.CardDefId
                        ? card.CardDefId
                        : $"{card.DisplayName}\n{card.CardDefId}",
                    ForeColor = Foreground,
                    AutoSize = true,
                    Margin = new Padding(0, 0, 6, 0),
                };
                var remove = new Button
                {
                    Text = "×",
                    Tag = card.CardDefId,
                    Width = 26,
                    Height = 26,
                    FlatStyle = FlatStyle.Flat,
                    BackColor = ColorTranslator.FromHtml("#334155"),
                    ForeColor = Foreground,
                    Padding = Padding.Empty,
                    Margin = Padding.Empty,
                    AccessibleName = $"从待锁定清单移除 {card.DisplayName}",
                };
                remove.Click += (_, _) =>
                {
                    _settings.DesiredCards.RemoveAll(item =>
                        string.Equals(
                            item.CardDefId,
                            card.CardDefId,
                            StringComparison.OrdinalIgnoreCase));
                    SaveLauncherSettings();
                    RefreshCardChips();
                };
                chip.Controls.Add(label);
                chip.Controls.Add(remove);
                label.Location = new Point(8, 7);
                remove.Location = new Point(label.Right + 4, 3);
                chip.Width = remove.Right + 3;
                chip.Height = Math.Max(34, label.Height + 10);
                _cardChipsPanel.Controls.Add(chip);
            }
        }
        finally
        {
            _cardChipsPanel.ResumeLayout();
        }
    }

    private string? PlanValidationMessage()
    {
        var stages = _settings.Plan?.Stages ?? [];
        if (stages.Count == 0)
        {
            return "请先编辑自动对战计划并添加至少一个阶段。";
        }
        for (var index = 0; index < stages.Count; index++)
        {
            var stage = stages[index];
            if (string.IsNullOrWhiteSpace(stage.Label)
                || string.IsNullOrWhiteSpace(stage.Mode)
                || string.IsNullOrWhiteSpace(stage.Strategy.ModelId)
                || string.IsNullOrWhiteSpace(stage.Strategy.DeckConfig))
            {
                return $"第 {index + 1} 个阶段配置不完整，请重新编辑计划。";
            }
            var strategy = _strategyCombo.Items
                .Cast<StrategyOption>()
                .FirstOrDefault(item =>
                    item.ModelId == stage.Strategy.ModelId
                    && string.Equals(
                        item.DeckPath,
                        stage.Strategy.DeckConfig,
                        StringComparison.OrdinalIgnoreCase));
            if (strategy is null || strategy.Usable == false
                || !File.Exists(strategy.DeckPath)
                || !File.Exists(strategy.Checkpoint))
            {
                return $"第 {index + 1} 个阶段的策略或模型当前不可用，请重新编辑计划。";
            }
            if (stage.Deck.Selection == "fixed"
                && stage.Deck.GameDeckSlot <= 0)
            {
                return $"第 {index + 1} 个阶段没有选择游戏卡组。";
            }
            if (stage.Goal.Kind == "continuous" && index != stages.Count - 1)
            {
                return "持续运行只能放在计划的最后。";
            }
            if (stage.Goal.Kind == "task"
                && stage.Goal.Scope == "specific"
                && string.IsNullOrWhiteSpace(stage.Goal.TargetId))
            {
                return $"第 {index + 1} 个阶段没有填写指定任务编号。";
            }
            if (stage.RefreshCheck
                && stage.Goal.Kind is not ("task" or "consume_resource"))
            {
                return $"第 {index + 1} 个阶段只有任务或票数目标才能开启定时检查。";
            }
        }
        if (stages.Any(stage => stage.Strategy.Kind == "task")
            && (!_autoClanBounties.Checked || !TaskBindingsReady()))
        {
            return "自动任务阶段需要开启联盟任务，并为各类任务选好策略和游戏卡组。";
        }
        return null;
    }

    private void StartRun()
    {
        if (!_startButton.Enabled)
        {
            UpdateReadiness();
            return;
        }

        if (!ConfirmControlFile(
                _stopFile,
                "检测到上次留下的 STOP 文件。清除停止标记并开始吗？"))
        {
            return;
        }
        if (!ConfirmControlFile(
                _pauseFile,
                "检测到 PAUSE 文件。清除暂停标记并开始吗？"))
        {
            return;
        }

        if (_modeCombo.SelectedItem is not Choice<string> mode
            || _strategyCombo.SelectedItem is not StrategyOption strategy)
        {
            UpdateReadiness();
            return;
        }
        if (
            _autoClanBounties.Checked
            && !SupportsClanBounties(mode.Value)
        )
        {
            MessageBox.Show(
                this,
                "自动联盟任务只支持天梯和征服模式。",
                "任务模式",
                MessageBoxButtons.OK,
                MessageBoxIcon.Information);
            return;
        }
        SaveLauncherSettings();
        var usingPlan = _usePlan.Checked;
        var planError = usingPlan ? PlanValidationMessage() : null;
        if (planError is not null)
        {
            MessageBox.Show(
                this,
                planError,
                "自动对战计划",
                MessageBoxButtons.OK,
                MessageBoxIcon.Information);
            return;
        }

        var startInfo = new ProcessStartInfo
        {
            FileName = _pythonPath,
            WorkingDirectory = _projectRoot!,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8,
        };
        startInfo.Environment["PYTHONUTF8"] = "1";

        var arguments = new List<string>();
        if (usingPlan)
        {
            var planPath = Path.Combine(
                _autoplayRoot,
                "plans",
                "launcher-plan.json");
            Directory.CreateDirectory(Path.GetDirectoryName(planPath)!);
            var planJson = JsonSerializer.Serialize(
                _settings.Plan,
                new JsonSerializerOptions
                {
                    WriteIndented = true,
                    PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
                });
            File.WriteAllText(
                planPath,
                planJson + Environment.NewLine,
                new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
            arguments.AddRange(
            [
                "-m",
                "snapbot.cli",
                "orchestrate",
                "--plan",
                planPath,
                "--out",
                Path.Combine(_autoplayRoot, "plans", "current"),
            ]);
            if (_claimMissionRewards.Checked)
            {
                arguments.Add("--claim-mission-rewards");
            }
            if (_claimShopRewards.Checked)
            {
                arguments.Add("--claim-shop-rewards");
            }
            if (_claimTokenRewards.Checked)
            {
                arguments.Add("--claim-token-rewards");
            }
            if (_claimGoldRewards.Checked)
            {
                arguments.Add("--claim-gold-rewards");
            }
            if (_claimLoginRewards.Checked)
            {
                arguments.Add("--claim-login-rewards");
            }
        }
        else
        {
            arguments.AddRange(
            [
                "-m",
                "snapbot.cli",
                "autoplay",
                "--mode",
                mode.Value,
                "--deck-config",
                strategy.DeckPath,
                "--model-id",
                strategy.ModelId,
                "--checkpoint",
                strategy.Checkpoint,
                "--device",
                (_deviceCombo.SelectedItem as Choice<string>)?.Value
                    ?? "auto",
                "--matches",
                ((int)_matchesInput.Value).ToString(),
                "--no-online-learning",
            ]);
            if (_claimMissionRewards.Checked)
            {
                arguments.Add("--claim-mission-rewards");
            }
            if (_claimShopRewards.Checked)
            {
                arguments.Add("--claim-shop-rewards");
            }
            if (_claimTokenRewards.Checked)
            {
                arguments.Add("--claim-token-rewards");
            }
            if (_claimGoldRewards.Checked)
            {
                arguments.Add("--claim-gold-rewards");
            }
            if (_claimLoginRewards.Checked)
            {
                arguments.Add("--claim-login-rewards");
            }
            if (_autoClanBounties.Checked)
            {
                arguments.Add("--auto-clan-bounties");
                arguments.Add("--clan-bounty-config");
                arguments.Add(_launcherSettingsPath);
            }
            if (!string.IsNullOrWhiteSpace(strategy.StrategyPath)
                && File.Exists(strategy.StrategyPath))
            {
                arguments.Add("--deck-strategy");
                arguments.Add(strategy.StrategyPath);
            }
        }
        foreach (var argument in arguments)
        {
            startInfo.ArgumentList.Add(argument);
        }

        try
        {
            _stopRequested = false;
            var process = new Process
            {
                StartInfo = startInfo,
                EnableRaisingEvents = true,
            };
            process.OutputDataReceived += (_, eventArgs) =>
                QueueProcessLine(eventArgs.Data, false);
            process.ErrorDataReceived += (_, eventArgs) =>
                QueueProcessLine(eventArgs.Data, true);
            process.Exited += (_, _) => QueueProcessExit(process);

            var matchCount = (int)_matchesInput.Value == 0
                ? "无限对局"
                : $"{_matchesInput.Value:0} 局";
            AppendLog(
                usingPlan
                    ? $"启动计划：{_settings.Plan.Name} · "
                        + $"{_settings.Plan.Stages.Count} 个阶段"
                    : $"启动 {mode.Text} · {strategy.Name} · "
                        + $"{strategy.ModelId} · {matchCount}",
                LogKind.Info);
            _activeProcessName = "自动对战";
            process.Start();
            _process = process;
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();
            SetRunningState(true);
            SetStatus("启动中", Amber);
        }
        catch (Exception exc)
        {
            _activeProcessName = "";
            AppendLog($"启动失败：{exc.Message}", LogKind.Error);
            SetStatus("启动失败", Danger);
            SetRunningState(false);
        }
    }

    private void StartCollectionRewardClaim()
    {
        if (_process is not null)
        {
            MessageBox.Show(
                this,
                "当前有任务正在运行。请等待任务结束或先停止任务，"
                    + "再领取收藏树奖励。",
                "任务正在运行",
                MessageBoxButtons.OK,
                MessageBoxIcon.Information);
            return;
        }
        if (_projectRoot is null || !File.Exists(_pythonPath))
        {
            MessageBox.Show(
                this,
                "未找到项目的 Python 环境，无法领取收藏树奖励。",
                "无法领取奖励",
                MessageBoxButtons.OK,
                MessageBoxIcon.Error);
            return;
        }

        var answer = MessageBox.Show(
            this,
            "将领取收藏树当前可领取的全部奖励。"
                + "过程中可能获得卡牌或变体，并会自动关闭奖励展示弹窗。"
                + Environment.NewLine
                + Environment.NewLine
                + "继续吗？",
            "领取收藏树全部奖励",
            MessageBoxButtons.YesNo,
            MessageBoxIcon.Warning,
            MessageBoxDefaultButton.Button2);
        if (answer != DialogResult.Yes)
        {
            return;
        }
        if (!ConfirmControlFile(
                _stopFile,
                "检测到上次留下的 STOP 文件。清除停止标记并领取奖励吗？")
            || !ConfirmControlFile(
                _pauseFile,
                "检测到 PAUSE 文件。清除暂停标记并领取奖励吗？"))
        {
            return;
        }

        var startInfo = new ProcessStartInfo
        {
            FileName = _pythonPath,
            WorkingDirectory = _projectRoot,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8,
        };
        startInfo.Environment["PYTHONUTF8"] = "1";
        foreach (var argument in new[]
                 {
                     "-m",
                     "snapbot.cli",
                     "claim-collection",
                     "--bridge-timeout",
                     "10",
                     "--out",
                     Path.Combine(_runsRoot, "collection-rewards"),
                 })
        {
            startInfo.ArgumentList.Add(argument);
        }

        try
        {
            var process = new Process
            {
                StartInfo = startInfo,
                EnableRaisingEvents = true,
            };
            process.OutputDataReceived += (_, eventArgs) =>
                QueueProcessLine(eventArgs.Data, false);
            process.ErrorDataReceived += (_, eventArgs) =>
                QueueProcessLine(eventArgs.Data, true);
            process.Exited += (_, _) => QueueProcessExit(process);

            AppendLog(
                "开始领取收藏树全部奖励，过程中会自动关闭奖励弹窗。",
                LogKind.Info);
            _stopRequested = false;
            _activeProcessName = "收藏树奖励领取";
            process.Start();
            _process = process;
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();
            SetRunningState(true);
            SetStatus("领取奖励", Blue);
        }
        catch (Exception exc)
        {
            _activeProcessName = "";
            AppendLog($"领取收藏树奖励失败：{exc.Message}", LogKind.Error);
            SetStatus("领取失败", Danger);
            SetRunningState(false);
        }
    }

    private bool ConfirmControlFile(string path, string question)
    {
        if (!File.Exists(path))
        {
            return true;
        }

        var result = MessageBox.Show(
            this,
            question,
            "控制标记",
            MessageBoxButtons.YesNo,
            MessageBoxIcon.Question,
            MessageBoxDefaultButton.Button2);
        if (result != DialogResult.Yes)
        {
            return false;
        }

        try
        {
            File.Delete(path);
            AppendLog($"已清除 {Path.GetFileName(path)}。", LogKind.Info);
            return true;
        }
        catch (Exception exc)
        {
            AppendLog(
                $"无法清除 {Path.GetFileName(path)}：{exc.Message}",
                LogKind.Error);
            return false;
        }
    }

    private void RequestStop()
    {
        if (_process is null)
        {
            return;
        }

        if (_stopRequested)
        {
            return;
        }

        _stopRequested = true;
        try
        {
            WriteControlFile(_stopFile, "stop requested from SNAP launcher");
            TryDeleteFile(_pauseFile);
            AppendLog(
                "已请求安全停止，等待自动任务退出。",
                LogKind.Warning);
            SetStatus("正在停止", Danger);
        }
        catch (Exception exc)
        {
            AppendLog($"写入停止标记失败：{exc.Message}", LogKind.Error);
        }

        var process = _process;
        if (process is not null)
        {
            _ = StopAfterGraceAsync(process);
        }
        UpdateControlButtons();
    }

    private async Task StopAfterGraceAsync(Process process)
    {
        try
        {
            using var timeout = new CancellationTokenSource(
                TimeSpan.FromSeconds(8));
            await process.WaitForExitAsync(timeout.Token);
            AppendLog("自动任务已安全停止。", LogKind.Info);
            return;
        }
        catch (OperationCanceledException)
        {
        }
        catch (InvalidOperationException)
        {
            AppendLog("自动任务已经退出。", LogKind.Info);
            return;
        }

        try
        {
            process.Refresh();
            if (!process.HasExited)
            {
                process.Kill(entireProcessTree: false);
                AppendLog(
                    "安全停止超时，仅终止当前 Python 进程。",
                    LogKind.Warning);
            }
        }
        catch (InvalidOperationException)
        {
            AppendLog("自动任务已经退出。", LogKind.Info);
        }
        catch (Exception exc)
        {
            AppendLog($"停止自动任务失败：{exc.Message}", LogKind.Error);
            SetStatus("停止失败", Danger);
        }
    }

    private void RequestPause()
    {
        if (_process is null)
        {
            return;
        }

        try
        {
            WriteControlFile(_pauseFile, "pause requested from SNAP launcher");
            AppendLog(
                "已请求暂停。当前对局结束后不会开始下一局。",
                LogKind.Warning);
            SetStatus("等待暂停", Amber);
        }
        catch (Exception exc)
        {
            AppendLog($"写入暂停标记失败：{exc.Message}", LogKind.Error);
        }
        UpdateControlButtons();
    }

    private void RequestContinue()
    {
        if (_process is null)
        {
            return;
        }

        try
        {
            if (File.Exists(_pauseFile))
            {
                File.Delete(_pauseFile);
            }
            AppendLog("已继续运行。", LogKind.Info);
            SetStatus("继续运行", Accent);
        }
        catch (Exception exc)
        {
            AppendLog($"继续失败：{exc.Message}", LogKind.Error);
        }
        UpdateControlButtons();
    }

    private void QueueProcessLine(string? line, bool isError)
    {
        if (string.IsNullOrWhiteSpace(line) || IsDisposed)
        {
            return;
        }

        try
        {
            BeginInvoke(() =>
            {
                var kind = isError || LooksLikeError(line)
                    ? LogKind.Error
                    : LooksLikeMatch(line)
                        ? LogKind.Match
                        : LogKind.Info;
                AppendLog(line, kind);
                if (!isError)
                {
                    SetStatusFromLine(line);
                    if (line.Contains(
                            "match ",
                            StringComparison.OrdinalIgnoreCase)
                        && line.Contains(
                            "ended",
                            StringComparison.OrdinalIgnoreCase))
                    {
                        ScanMatchResults();
                    }
                }
            });
        }
        catch (InvalidOperationException)
        {
            // The form was disposed while the child process was exiting.
        }
    }

    private void QueueProcessExit(Process process)
    {
        if (IsDisposed)
        {
            return;
        }

        try
        {
            BeginInvoke(() =>
            {
                var stoppedByUser = _stopRequested;
                var processName = _activeProcessName;
                int exitCode;
                try
                {
                    exitCode = process.ExitCode;
                }
                catch (Exception)
                {
                    exitCode = -1;
                }

                if (stoppedByUser)
                {
                    AppendLog("任务已停止。", LogKind.Success);
                }
                else
                {
                    AppendLog(
                        exitCode == 0
                            ? (
                                processName == "收藏树奖励领取"
                                    ? "收藏树奖励领取完成。"
                                    : "任务已结束。"
                            )
                            : $"任务退出，代码 {exitCode}。请查看上方错误信息。",
                        exitCode == 0 ? LogKind.Success : LogKind.Error);
                }
                if (ReferenceEquals(_process, process))
                {
                    _process = null;
                }
                process.Dispose();
                _activeProcessName = "";
                TryDeleteFile(_pauseFile);
                ScanMatchResults();
                SetRunningState(false);
                SetStatus(
                    stoppedByUser
                        ? "已停止"
                        : exitCode == 0 ? "已结束" : "异常退出",
                    stoppedByUser || exitCode == 0 ? MutedText : Danger);
                UpdateReadiness();
            });
        }
        catch (InvalidOperationException)
        {
            process.Dispose();
        }
    }

    private void SetRunningState(bool running)
    {
        if (!running)
        {
            _process = null;
            _stopRequested = false;
            _activeProcessName = "";
        }

        _modeCombo.Enabled = !running;
        _strategyCombo.Enabled = !running;
        _deviceCombo.Enabled = !running;
        _matchesInput.Enabled = !running;
        _claimMissionRewards.Enabled = !running;
        _claimShopRewards.Enabled = !running;
        _claimTokenRewards.Enabled = !running;
        _claimGoldRewards.Enabled = !running;
        _claimLoginRewards.Enabled = !running;
        _cardLockNames.Enabled = !running;
        _claimCollectionRewardsButton.Enabled = !running;
        _claimBattlepassButton.Enabled = !running;
        _autoClanBounties.Enabled = !running;
        _allowSkillTasks.Enabled = !running;
        _allowActivateTasks.Enabled = !running;
        _usePlan.Enabled = !running;
        _editPlanButton.Enabled = !running;
        foreach (var combo in _taskDeckCombos.Values)
        {
            combo.Enabled = !running;
        }
        foreach (var slot in _taskDeckSlots.Values)
        {
            slot.Enabled = !running;
        }
        _refreshButton.Enabled = !running;
        _startButton.Enabled = !running;
        _progress.Visible = running;
        UpdateControlButtons();
    }

    private void UpdateControlButtons()
    {
        var running = _process is not null;
        _stopButton.Enabled = running && !_stopRequested;
        _pauseButton.Enabled =
            running
            && _activeProcessName == "自动对战"
            && !_stopRequested
            && !File.Exists(_pauseFile);
        _continueButton.Enabled =
            running
            && _activeProcessName == "自动对战"
            && !_stopRequested
            && File.Exists(_pauseFile);
        _startButton.Enabled = !running && HasValidLaunchSelection();
        _claimCollectionRewardsButton.Enabled =
            !running
            && _projectRoot is not null
            && File.Exists(_pythonPath);
        _editPlanButton.Enabled = !running && _projectRoot is not null;
    }

    private bool HasValidLaunchSelection()
    {
        if (_usePlan.Checked)
        {
            return _projectRoot is not null
                && File.Exists(_pythonPath)
                && PlanValidationMessage() is null;
        }
        var strategy = _strategyCombo.SelectedItem as StrategyOption;
        var mode = (_modeCombo.SelectedItem as Choice<string>)?.Value;
        if (_autoClanBounties.Checked && !SupportsClanBounties(mode))
        {
            return false;
        }
        if (_autoClanBounties.Checked && !TaskBindingsReady())
        {
            return false;
        }
        return _projectRoot is not null
            && File.Exists(_pythonPath)
            && strategy is not null
            && strategy.Usable != false
            && File.Exists(strategy.DeckPath)
            && File.Exists(strategy.Checkpoint);
    }

    private static bool SupportsClanBounties(string? mode) =>
        string.Equals(mode, "ranked", StringComparison.OrdinalIgnoreCase)
        || string.Equals(mode, "ai-test", StringComparison.OrdinalIgnoreCase)
        || (mode ?? "").StartsWith(
            "conquest-",
            StringComparison.OrdinalIgnoreCase);

    private void LogClanBountyCompatibilityWarning()
    {
        var mode = (_modeCombo.SelectedItem as Choice<string>)?.Value;
        if (
            _autoClanBounties.Checked
            && mode is not null
            && !SupportsClanBounties(mode))
        {
            AppendLog(
                "自动联盟任务仅支持试炼之地、天梯和征服；请切换模式。",
                LogKind.Warning);
        }
    }

    private bool TaskBindingsReady()
    {
        if (
            _taskDeckCombos["any"].SelectedItem
            is not StrategyOption
        )
        {
            return false;
        }
        foreach (var (category, strategyCombo) in _taskDeckCombos)
        {
            if (strategyCombo.SelectedItem is not StrategyOption)
            {
                continue;
            }
            if (
                _taskDeckSlots[category].SelectedItem
                is not GameDeckOption deck
                || deck.Slot <= 0
            )
            {
                return false;
            }
        }
        return true;
    }

    private void SetStatusFromLine(string line)
    {
        if (line.Contains("检查发现", StringComparison.Ordinal)
            || line.Contains("检查：", StringComparison.Ordinal))
        {
            SetStatus("检查任务刷新", Blue);
        }
        else if (line.Contains("目标完成", StringComparison.Ordinal))
        {
            SetStatus("阶段完成，准备切换", Blue);
        }
        else if (line.Contains("计划已完成", StringComparison.Ordinal))
        {
            SetStatus("计划已完成", Accent);
        }
        else if (line.Contains("waiting for match", StringComparison.OrdinalIgnoreCase))
        {
            SetStatus("等待开局", Amber);
        }
        else if (line.Contains("match started", StringComparison.OrdinalIgnoreCase))
        {
            SetStatus("对战中", Accent);
        }
        else if (line.Contains("match ", StringComparison.OrdinalIgnoreCase)
                 && line.Contains("ended", StringComparison.OrdinalIgnoreCase))
        {
            SetStatus("结算中", Blue);
        }
        else if (line.Contains("online update", StringComparison.OrdinalIgnoreCase))
        {
            SetStatus("在线更新", Blue);
        }
        else if (line.Contains("paused before next match", StringComparison.OrdinalIgnoreCase))
        {
            SetStatus("已暂停", Amber);
        }
        else if (line.Contains("resumed", StringComparison.OrdinalIgnoreCase))
        {
            SetStatus("对战中", Accent);
        }
        else if (line.Contains("stop_requested", StringComparison.OrdinalIgnoreCase))
        {
            SetStatus("已停止", MutedText);
        }
    }

    private void SetStatus(string text, Color color)
    {
        _statusLabel.Text = text;
        _statusLabel.BackColor = color;
        _statusLabel.ForeColor =
            color == Accent || color == Amber
                ? ColorTranslator.FromHtml("#0F172A")
                : Foreground;
    }

    private void AppendLog(string text, LogKind kind)
    {
        if (IsDisposed)
        {
            return;
        }
        if (InvokeRequired)
        {
            BeginInvoke(() => AppendLog(text, kind));
            return;
        }

        var color = kind switch
        {
            LogKind.Error => ColorTranslator.FromHtml("#FCA5A5"),
            LogKind.Warning => ColorTranslator.FromHtml("#FDE68A"),
            LogKind.Match => ColorTranslator.FromHtml("#86EFAC"),
            LogKind.Success => Accent,
            _ => LogText,
        };
        _logBox.SelectionStart = _logBox.TextLength;
        _logBox.SelectionLength = 0;
        _logBox.SelectionColor = MutedText;
        _logBox.AppendText($"{DateTime.Now:HH:mm:ss}  ");
        _logBox.SelectionColor = color;
        _logBox.AppendText(text + Environment.NewLine);
        _logBox.SelectionColor = LogText;
        _logBox.SelectionStart = _logBox.TextLength;
        _logBox.ScrollToCaret();
    }

    private static bool LooksLikeError(string line) =>
        line.Contains("error", StringComparison.OrdinalIgnoreCase)
        || line.Contains("failed", StringComparison.OrdinalIgnoreCase)
        || line.Contains("blocked", StringComparison.OrdinalIgnoreCase)
        || line.Contains("not found", StringComparison.OrdinalIgnoreCase)
        || line.Contains("无法", StringComparison.Ordinal)
        || line.Contains("失败", StringComparison.Ordinal);

    private static bool LooksLikeMatch(string line) =>
        line.Contains("match", StringComparison.OrdinalIgnoreCase)
        || line.Contains("对局", StringComparison.Ordinal);

    private void WriteControlFile(string path, string text)
    {
        if (_projectRoot is null)
        {
            throw new InvalidOperationException("项目目录不可用");
        }
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        File.WriteAllText(
            path,
            $"{DateTimeOffset.Now:O} {text}{Environment.NewLine}",
            Encoding.UTF8);
    }

    private static void TryDeleteFile(string path)
    {
        try
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
        catch (Exception)
        {
            // A stop marker must never be lost because cleanup failed.
        }
    }

    private string? ResolveProjectPath(string? value)
    {
        if (string.IsNullOrWhiteSpace(value) || _projectRoot is null)
        {
            return null;
        }
        var normalized = value.Replace(
            '/',
            Path.DirectorySeparatorChar);
        return Path.GetFullPath(
            Path.IsPathRooted(normalized)
                ? normalized
                : Path.Combine(_projectRoot, normalized));
    }

    private static string? ReadString(
        JsonElement element,
        string propertyName) =>
        element.TryGetProperty(propertyName, out var value)
        && value.ValueKind == JsonValueKind.String
            ? value.GetString()
            : null;

    private static string? FindProjectRoot()
    {
        var configured = Environment.GetEnvironmentVariable(
            "SNAP_PROJECT_ROOT");
        if (!string.IsNullOrWhiteSpace(configured)
            && IsProjectRoot(configured))
        {
            return Path.GetFullPath(configured);
        }
        var starts = new[]
        {
            AppContext.BaseDirectory,
            Environment.CurrentDirectory,
        };
        foreach (var start in starts)
        {
            var directory = new DirectoryInfo(start);
            for (var depth = 0; directory is not null && depth < 10; depth++)
            {
                if (IsProjectRoot(directory.FullName))
                {
                    return directory.FullName;
                }
                directory = directory.Parent;
            }
        }
        return null;
    }

    private static bool IsProjectRoot(string directory) =>
        Directory.Exists(Path.Combine(directory, "snapbot"))
        && (File.Exists(Path.Combine(directory, "pyproject.toml"))
            || File.Exists(Path.Combine(directory, "requirements.txt")));

    private static string? ResolvePythonPath(string? projectRoot)
    {
        var configured = Environment.GetEnvironmentVariable("SNAP_PYTHON");
        if (!string.IsNullOrWhiteSpace(configured)
            && File.Exists(configured))
        {
            return Path.GetFullPath(configured);
        }
        if (projectRoot is null)
        {
            return null;
        }
        var candidates = new List<string>
        {
            Path.Combine(
                projectRoot,
                ".venv",
                "Scripts",
                "python.exe"),
            Path.Combine(
                projectRoot,
                "venv",
                "Scripts",
                "python.exe"),
        };
        var virtualEnvironment = Environment.GetEnvironmentVariable(
            "VIRTUAL_ENV");
        if (!string.IsNullOrWhiteSpace(virtualEnvironment))
        {
            candidates.Add(Path.Combine(
                virtualEnvironment,
                "Scripts",
                "python.exe"));
        }
        foreach (var directory in (
                     Environment.GetEnvironmentVariable("PATH") ?? "")
                 .Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
        {
            candidates.Add(Path.Combine(directory.Trim('"'), "python.exe"));
        }
        return candidates.FirstOrDefault(File.Exists);
    }

    private bool HasInstalledModelCheckpoint() =>
        Directory.Exists(_modelsRoot)
        && Directory
            .EnumerateDirectories(_modelsRoot)
            .Any(directory => Directory
                .EnumerateFiles(
                    directory,
                    "*.pt",
                    SearchOption.TopDirectoryOnly)
                .Any());

    private enum LogKind
    {
        Info,
        Match,
        Success,
        Warning,
        Error,
    }
}
