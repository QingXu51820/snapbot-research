namespace SnapAutoplayLauncher;

internal sealed class LauncherPlanDocument
{
    public string Name { get; set; } = "我的自动对战计划";
    public List<LauncherPlanStage> Stages { get; set; } = [];
}

internal sealed class LauncherPlanStage
{
    public string Id { get; set; } = Guid.NewGuid().ToString("N");
    public string Label { get; set; } = "";
    public string Mode { get; set; } = "ai-test";
    public PlanGoal Goal { get; set; } = new();
    public PlanStrategy Strategy { get; set; } = new();
    public PlanDeck Deck { get; set; } = new();
    public bool RefreshCheck { get; set; }

    public LauncherPlanStage Copy() => new()
    {
        Id = Guid.NewGuid().ToString("N"),
        Label = Label,
        Mode = Mode,
        Goal = Goal.Copy(),
        Strategy = Strategy.Copy(),
        Deck = Deck.Copy(),
        RefreshCheck = RefreshCheck,
    };
}

internal sealed class PlanGoal
{
    public string Kind { get; set; } = "matches";
    public string Scope { get; set; } = "any";
    public string TargetId { get; set; } = "";
    public string Resource { get; set; } = "tickets";
    public int Count { get; set; } = 1;
    public int Seconds { get; set; }

    public PlanGoal Copy() => (PlanGoal)MemberwiseClone();
}

internal sealed class PlanStrategy
{
    public string Kind { get; set; } = "model";
    public string ModelId { get; set; } = "";
    public string DeckConfig { get; set; } = "";
    public string Checkpoint { get; set; } = "";
    public string DeckStrategy { get; set; } = "";
    public string Device { get; set; } = "auto";
    public bool AutoClanBounties { get; set; }

    public PlanStrategy Copy() => (PlanStrategy)MemberwiseClone();
}

internal sealed class PlanDeck
{
    public string Selection { get; set; } = "fixed";
    public int GameDeckSlot { get; set; }

    public PlanDeck Copy() => (PlanDeck)MemberwiseClone();
}
