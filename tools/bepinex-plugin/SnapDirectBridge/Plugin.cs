using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Threading;
using App.View;
using App.Shop.View.CardShopModuleItems;
using BepInEx;
using BepInEx.Logging;
using BepInEx.Unity.IL2CPP;
using CubeUnity.App.Game;
using CubeUnity.App.GameMode;
using CubeUnity.App.State;
using CubeUnity.App.State.ViewModels;
using CubeUnity.App.View;
using CubeUnity.App.View.BattlePass;
using CubeUnity.Ui;
using Cube.Common;
using CubeDef;
using CubeMission;
using Cube.Reward;
using EnhancedUI.EnhancedScroller;
using Il2CppInterop.Runtime.InteropTypes.Arrays;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.UI;

namespace SnapDirectBridge;

[BepInPlugin("local.snap.direct-bridge", "SNAP Direct Bridge", "0.1.0")]
public sealed class Plugin : BasePlugin
{
    public override void Load()
    {
        AddComponent<BridgeBehaviour>();
        Log.LogInfo("SNAP Direct Bridge loaded");
    }
}

public sealed class BridgeBehaviour : MonoBehaviour
{
    private const int Port = 51888;

    private sealed class Request
    {
        public string Line = "";
        public readonly ManualResetEventSlim Done = new(false);
        public string Response = "ERR no response";
    }

    private readonly ConcurrentQueue<Request> _requests = new();
    private readonly ConcurrentQueue<string> _diagnostics = new();
    private Thread? _serverThread;
    private TcpListener? _listener;
    private static string? _lastFinishedBattleState;

    public BridgeBehaviour(IntPtr ptr) : base(ptr)
    {
    }

    public void Awake()
    {
        if (_serverThread != null)
        {
            return;
        }

        _serverThread = new Thread(ServerLoop)
        {
            IsBackground = true,
            Name = "SNAP-Direct-Bridge",
        };
        _serverThread.Start();
    }

    public void OnDestroy()
    {
        _listener?.Stop();
    }

    public void Update()
    {
        while (_diagnostics.TryDequeue(out var diagnostic))
        {
            Debug.LogWarning(diagnostic);
        }

        while (_requests.TryDequeue(out var request))
        {
            try
            {
                request.Response = Process(request.Line);
            }
            catch (Exception error)
            {
                request.Response = "ERR " + error.GetType().Name + ": " + error.Message;
            }
            finally
            {
                request.Done.Set();
            }
        }
    }

    private void ServerLoop()
    {
        _listener = new TcpListener(IPAddress.Loopback, Port);
        _listener.Start();
        while (true)
        {
            TcpClient client;
            try
            {
                client = _listener.AcceptTcpClient();
            }
            catch
            {
                return;
            }

            try
            {
                using (client)
                using (var stream = client.GetStream())
                using (var reader = new StreamReader(stream, Encoding.UTF8, leaveOpen: true))
                using (var writer = new StreamWriter(stream, new UTF8Encoding(false), leaveOpen: true))
                {
                    string? line;
                    while ((line = reader.ReadLine()) != null)
                    {
                        var request = new Request { Line = line.Trim() };
                        _requests.Enqueue(request);
                        if (!request.Done.Wait(TimeSpan.FromSeconds(10)))
                        {
                            request.Response = "ERR timed out waiting for game thread";
                        }
                        writer.WriteLine(request.Response);
                        writer.Flush();
                    }
                }
            }
            catch (Exception error)
            {
                _diagnostics.Enqueue(
                    "Bridge client disconnected: "
                    + error.GetType().Name
                    + ": "
                    + error.Message
                );
            }
        }
    }

    private static string Process(string line)
    {
        var parts = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length == 0)
        {
            return "ERR empty command";
        }

        var provider = UnityEngine.Object.FindFirstObjectByType<GameViewControllerProvider>(
            FindObjectsInactive.Include
        );
        var controller = provider?.GameViewController;

        switch (parts[0].ToUpperInvariant())
        {
            case "PING":
                return "OK pong";
            case "INSPECT":
                return $"OK provider={(provider != null)} controller={(controller != null)}";
            case "LOCATIONS":
                return Locations(controller);
            case "BATTLE":
                return BattleState(controller);
            case "MATCHRESULT":
                return _lastFinishedBattleState
                    ?? (
                        controller == null
                            ? "ERR no finished match result"
                            : BattleState(controller)
                    );
            case "SPECIAL":
                return SpecialState(controller);
            case "ENDTURN":
                return EndTurn();
            case "UI":
                return ListButtons();
            case "CARDSHOP":
                return DescribeCardShop();
            case "BATTLEPASSCACHES":
                return BattlePassCaches();
            case "DIALOGS":
                return ListDialogs();
            case "OVERLAYS":
                return ListOverlays();
            case "DISMISSOVERLAYS":
                return DismissOverlays();
            case "CLICK":
                if (parts.Length != 2)
                {
                    return "ERR CLICK requires buttonInstanceId";
                }
                return ClickButton(int.Parse(parts[1]));
            case "CLICKPOINTER":
                if (parts.Length != 2)
                {
                    return "ERR CLICKPOINTER requires buttonInstanceId";
                }
                return ClickButtonPointer(int.Parse(parts[1]));
            case "BUTTONSCREEN":
                if (parts.Length != 2)
                {
                    return "ERR BUTTONSCREEN requires buttonInstanceId";
                }
                return ButtonScreenPoint(int.Parse(parts[1]));
            case "SCROLLTO":
                if (parts.Length != 2)
                {
                    return "ERR SCROLLTO requires buttonInstanceId";
                }
                return ScrollButtonIntoView(int.Parse(parts[1]));
            case "CLICKPATH":
                var pathQuery = line.Substring(parts[0].Length).Trim();
                if (pathQuery.Length == 0)
                {
                    return "ERR CLICKPATH requires a path fragment";
                }
                return ClickButtonByPath(pathQuery);
            case "CLICKUI":
                var uiPathQuery = line.Substring(parts[0].Length).Trim();
                if (uiPathQuery.Length == 0)
                {
                    return "ERR CLICKUI requires a path fragment";
                }
                return ClickUiByPath(uiPathQuery);
            case "MISSIONCLAIMS":
                return ListMissionClaims();
            case "COLLECTIONCLAIMS":
                return ListCollectionClaims();
            case "COLLECTIONTARGETS":
                return ListCollectionTargets();
            case "COLLECTIONSCROLL":
                if (parts.Length != 2)
                {
                    return "ERR COLLECTIONSCROLL requires dataIndex";
                }
                return ScrollCollectionTo(int.Parse(parts[1]));
            case "MISSIONINFO":
                return DescribeMissionControls();
            case "BOUNTYSTATE":
                return ClanBountyState();
            case "TEAMUPSTATE":
                return TeamClashState();
            case "TEAMUPSELECT":
                if (parts.Length != 2)
                {
                    return "ERR TEAMUPSELECT requires deckGroupId";
                }
                return SelectTeamClashGroup(parts[1]);
            case "TEAMUPSELECTDECK":
                if (parts.Length != 2)
                {
                    return "ERR TEAMUPSELECTDECK requires deckGroupId";
                }
                return SelectTeamClashDeck(parts[1]);
            case "TEAMUPCLAIM":
                if (parts.Length != 2)
                {
                    return "ERR TEAMUPCLAIM requires missionId";
                }
                return ClaimTeamClashMission(parts[1]);
            case "TEAMUPCLAIMREWARD":
                if (parts.Length != 2)
                {
                    return "ERR TEAMUPCLAIMREWARD requires milestoneIndex";
                }
                return ClaimTeamClashReward(int.Parse(parts[1]));
            case "TEAMUPCLOSETRACK":
                return CloseTeamClashRewardTrack();
            case "GRABBOUNTY":
                if (parts.Length != 2)
                {
                    return "ERR GRABBOUNTY requires missionId";
                }
                return GrabClanBounty(parts[1]);
            case "CLAIMBOUNTY":
                if (parts.Length != 2)
                {
                    return "ERR CLAIMBOUNTY requires missionId";
                }
                return ClaimClanBounty(parts[1]);
            case "DECKS":
                return ListDecks();
            case "SELECTDECK":
                if (parts.Length != 2)
                {
                    return "ERR SELECTDECK requires slot";
                }
                return SelectDeck(int.Parse(parts[1]));
            case "CONQUEST":
                if (parts.Length != 2)
                {
                    return "ERR CONQUEST requires tierIndex";
                }
                return SelectConquestTier(int.Parse(parts[1]));
            case "CONQUESTS":
                return DescribeConquestScrollers();
            case "STAGE":
                if (parts.Length != 3)
                {
                    return "ERR STAGE requires cardEntityId locationEntityId";
                }
                return Stage(
                    controller,
                    int.Parse(parts[1]),
                    int.Parse(parts[2])
                );
            case "ZOOM":
                if (parts.Length != 2)
                {
                    return "ERR ZOOM requires cardEntityId";
                }
                return Zoom(controller, int.Parse(parts[1]));
            case "UNZOOM":
                if (parts.Length != 2)
                {
                    return "ERR UNZOOM requires cardEntityId";
                }
                return UnZoom(controller, int.Parse(parts[1]));
            case "ACTIVATE":
                if (parts.Length != 2)
                {
                    return "ERR ACTIVATE requires cardEntityId";
                }
                return Activate(controller, int.Parse(parts[1]));
            default:
                return "ERR unknown command";
        }
    }

    private static string Locations(GameViewController? controller)
    {
        if (controller == null)
        {
            return "ERR controller not active";
        }

        var entries = new List<string>();
        var locationControllers = controller.GetLocationControllers();
        for (var index = 0; index < 3; index++)
        {
            LocationController? locationController;
            try
            {
                locationController = locationControllers[index];
            }
            catch (IndexOutOfRangeException)
            {
                break;
            }
            var model = locationController?.LocationModel;
            if (model == null)
            {
                continue;
            }
            entries.Add($"{model.SlotIndex}:{model.EntityId}");
        }
        return "OK " + string.Join(",", entries);
    }

    private static string BattleState(GameViewController? controller)
    {
        if (controller == null)
        {
            return "ERR controller not active";
        }

        var gameView = UnityEngine.Object.FindFirstObjectByType<GameView>(
            FindObjectsInactive.Include
        );
        if (gameView == null)
        {
            return "ERR GameView not active";
        }

        var game = gameView.GameState;
        var localPlayer = gameView.LocalPlayer;
        var inputManager = UnityEngine.Object.FindFirstObjectByType<GameInputManager>(
            FindObjectsInactive.Include
        );
        if (game == null || localPlayer == null)
        {
            return "ERR game state not ready";
        }

        var localIsPlayer1 = true;
        try
        {
            var players = game.Players;
            localIsPlayer1 =
                players[0] == null
                || players[0].EntityId == localPlayer.EntityId;
        }
        catch
        {
            localIsPlayer1 = localPlayer.EntityId == 1;
        }

        var playedThisTurn = 0;
        var finished =
            game.ClientResultMessage != null
            || game.ServerResultMessage != null;
        var winnerEntityId = game.Winner == null
            ? 0
            : game.Winner.EntityId;
        var entries = new List<string>
        {
            $"turn={gameView.Turn}",
            $"energy={localPlayer.CurrentEnergy}",
            $"finished={finished}",
            $"localPlayer={localPlayer.EntityId}",
            $"localIsPlayer1={localIsPlayer1}",
            $"league={game.LeagueDefId}",
            $"cubeValue={game.CubeValue}",
            $"startingCubeValue={game.StartingCubeValue}",
            $"maxCubeValue={game.MaxCubeValue}",
            $"stakesEnd={game.StakesMultiplierEndOfGame}",
            $"winnerEntityId={winnerEntityId}",
        };
        try
        {
            var deckCards = localPlayer.Deck.Cards;
            var deckIds = new List<string>();
            var deckEntities = new List<int>();
            for (var index = 0; index < 20; index++)
            {
                CubeGame.Card deckCard;
                try
                {
                    deckCard = deckCards[index];
                }
                catch
                {
                    break;
                }
                if (deckCard != null)
                {
                    deckIds.Add(deckCard.CardDefId.Key);
                    deckEntities.Add(deckCard.EntityId);
                }
            }
            deckIds.Sort(StringComparer.Ordinal);
            entries.Add($"deckCount={deckIds.Count}");
            entries.Add($"deck={string.Join(",", deckIds)}");
            entries.Add($"deckEntities={string.Join(",", deckEntities)}");
        }
        catch
        {
            entries.Add("deckCount=0");
            entries.Add("deck=");
            entries.Add("deckEntities=");
        }
        try
        {
            var players = game.Players;
            var opponent = players[0].EntityId == localPlayer.EntityId
                ? players[1]
                : players[0];
            var opponentHandCount = 0;
            for (var index = 0; index < 20; index++)
            {
                try
                {
                    if (opponent.Hand.Cards[index] != null)
                    {
                        opponentHandCount++;
                    }
                }
                catch
                {
                    break;
                }
            }
            var opponentDeckCount = 0;
            for (var index = 0; index < 20; index++)
            {
                try
                {
                    if (opponent.Deck.Cards[index] != null)
                    {
                        opponentDeckCount++;
                    }
                }
                catch
                {
                    break;
                }
            }
            entries.Add($"opponentHandCount={opponentHandCount}");
            entries.Add($"opponentDeckCount={opponentDeckCount}");
        }
        catch
        {
            entries.Add("opponentHandCount=0");
            entries.Add("opponentDeckCount=0");
        }

        var cards = localPlayer.Hand.Cards;
        for (var index = 0; index < 7; index++)
        {
            CubeGame.Card card;
            try
            {
                card = cards[index];
            }
            catch
            {
                break;
            }
            if (card == null)
            {
                continue;
            }

            var draggable = false;
            var displayedCost = CurrentCost(card);
            try
            {
                var cardView = controller.GetCardView(card.EntityId);
                draggable = cardView != null
                    && inputManager != null
                    && inputManager.CanDragCard(cardView);
                if (cardView != null)
                {
                    displayedCost = cardView.CurrentCost;
                }
            }
            catch
            {
                draggable = false;
            }
            entries.Add(
                $"hand{index}={card.EntityId}:{card.CardDefId.Key}:"
                        + $"cost{displayedCost}:defcost{card.DefCost}:"
                    + $"power{CurrentPower(card)}:defpower{card.DefPower}:"
                    + $"quickdraw{CardQuickdraw(card)}:"
                    + $"abilitytext{CardAbilityTextDefId(card)}:"
                    + $"draggable{draggable}"
            );
        }

        var locations = gameView.LocationControllers;
        for (var index = 0; index < 3; index++)
        {
            LocationController? locationController;
            try
            {
                locationController = locations[index];
            }
            catch (IndexOutOfRangeException)
            {
                break;
            }
            var location = locationController?.LocationModel;
            if (location == null)
            {
                continue;
            }
            try
            {
                playedThisTurn += location.GetNumCardsPlayedThisTurn(localPlayer);
            }
            catch
            {
                // A location can be replaced or destroyed while it is inspected.
            }
            var slot = location.SlotIndex;
            var friendlyPower = localIsPlayer1
                ? location.CurPlayer1Power
                : location.CurPlayer2Power;
            var opponentPower = localIsPlayer1
                ? location.CurPlayer2Power
                : location.CurPlayer1Power;
            entries.Add(
                $"loc{slot}={location.EntityId}:{location.LocationDefId.Key}:"
                    + $"friendly={friendlyPower}:opponent={opponentPower}:"
                    + $"p1={location.CurPlayer1Power}:p2={location.CurPlayer2Power}:"
                    + $"winner={location.WinnerEntityId}"
            );
            var locationCards = location.Cards;
            for (var cardIndex = 0; cardIndex < 8; cardIndex++)
            {
                CubeGame.Card locationCard;
                try
                {
                    locationCard = locationCards[cardIndex];
                }
                catch
                {
                    break;
                }
                if (locationCard == null)
                {
                    continue;
                }
                var owner = locationCard.Owner == localPlayer ? 0 : 1;
                var draggable = false;
                var activatable = false;
                if (owner == 0)
                {
                    try
                    {
                        var stagingOption = controller.GetStagingOption(
                            locationCard.EntityId
                        ).ToString();
                        draggable = stagingOption.Contains(
                            "Move",
                            StringComparison.OrdinalIgnoreCase
                        );
                        activatable = stagingOption.Contains(
                            "Activate",
                            StringComparison.OrdinalIgnoreCase
                        );
                    }
                    catch
                    {
                        draggable = false;
                        activatable = false;
                    }
                }
                entries.Add(
                    $"loc{slot}card{cardIndex}={owner}:{locationCard.EntityId}:"
                        + $"{locationCard.CardDefId.Key}:{CurrentPower(locationCard)}:"
                        + $"draggable{draggable}:activatable{activatable}:"
                        + $"revealed{locationCard.Revealed}:"
                        + $"textremoved{locationCard.TextRemoved}:"
                        + $"cost{DisplayedCost(locationCard, controller)}:"
                        + $"defcost{locationCard.DefCost}:"
                        + $"abilitytext{CardAbilityTextDefId(locationCard)}:"
                        + $"resolution{locationCard.LatestResolutionOrder}"
                );
            }
        }
        entries.Add($"playedThisTurn={playedThisTurn}");

        var response = "OK " + string.Join(";", entries);
        if (!finished && gameView.Turn > 0)
        {
            _lastFinishedBattleState = null;
        }
        else if (finished && winnerEntityId != 0 && game.CubeValue > 0)
        {
            _lastFinishedBattleState = response;
        }
        return response;
    }

    private static string SpecialState(GameViewController? controller)
    {
        if (controller == null)
        {
            return "ERR controller not active";
        }
        var gameView = UnityEngine.Object.FindFirstObjectByType<GameView>(
            FindObjectsInactive.Include
        );
        var game = gameView?.GameState;
        var localPlayer = gameView?.LocalPlayer;
        if (game == null || localPlayer == null)
        {
            return "ERR game state not ready";
        }

        var entries = new List<string>();
        var handCards = localPlayer.Hand.Cards;
        for (var cardIndex = 0; cardIndex < 7; cardIndex++)
        {
            CubeGame.Card card;
            try
            {
                card = handCards[cardIndex];
            }
            catch
            {
                break;
            }
            if (card?.CardDefId.Key != "NicoMinoru")
            {
                continue;
            }
            for (
                var abilityIndex = 0;
                abilityIndex < 64;
                abilityIndex++
            )
            {
                try
                {
                    var ability = card.Abilities[abilityIndex];
                    var spell =
                        CubeGame.NicoMinoruBehavior.GetNextSpellCardDefId(
                            game,
                            ability
                        );
                    if (spell != null)
                    {
                        entries.Add($"nico_eid={card.EntityId}");
                        entries.Add($"nico_spell={spell.Key}");
                        break;
                    }
                }
                catch (IndexOutOfRangeException)
                {
                    break;
                }
                catch
                {
                    // The spell ability is not active on this ability slot.
                }
            }
        }

        var shotsLoaded = 0;
        for (var cardIndex = 0; cardIndex < 7; cardIndex++)
        {
            CubeGame.Card card;
            try
            {
                card = handCards[cardIndex];
            }
            catch
            {
                break;
            }
            if (card == null || card.Owner != localPlayer)
            {
                continue;
            }
            for (
                var abilityIndex = 0;
                abilityIndex < 64;
                abilityIndex++
            )
            {
                try
                {
                    var ability = card.Abilities[abilityIndex];
                    var value = ability.GetContext(
                        CubeGame.ThanosFracturedFrontierBehavior.ShotsLoaded
                    );
                    if (value != 0)
                    {
                        shotsLoaded = value;
                        break;
                    }
                }
                catch (IndexOutOfRangeException)
                {
                    break;
                }
                catch
                {
                    // This card does not carry Thanos shot context.
                }
            }
            if (shotsLoaded != 0)
            {
                break;
            }
        }
        entries.Add($"thanos_shots_mask={shotsLoaded}");
        return "OK " + string.Join(";", entries);
    }

    private static int CurrentCost(CubeGame.Card card)
    {
        return card.Cost == null ? card.DefCost : card.Cost.Value;
    }

    private static int DisplayedCost(
        CubeGame.Card card,
        GameViewController controller
    )
    {
        try
        {
            var cardView = controller.GetCardView(card.EntityId);
            if (cardView != null)
            {
                return cardView.CurrentCost;
            }
        }
        catch
        {
            // Fall back to the card model cost when no view is mounted.
        }
        return CurrentCost(card);
    }

    private static int CurrentPower(CubeGame.Card card)
    {
        return card.Power == null ? card.DefPower : card.Power.Value;
    }

    private static bool CardQuickdraw(CubeGame.Card card)
    {
        try
        {
            return card.IsQuickdrawActive();
        }
        catch
        {
            return false;
        }
    }

    private static string CardAbilityTextDefId(CubeGame.Card card)
    {
        try
        {
            var abilityText = card.GetAbilityTextCardDefId();
            var key = abilityText?.Key;
            return string.IsNullOrEmpty(key)
                ? card.CardDefId.Key
                : key;
        }
        catch
        {
            return card.CardDefId.Key;
        }
    }

    private static string EndTurn()
    {
        var gameView = UnityEngine.Object.FindFirstObjectByType<GameView>(
            FindObjectsInactive.Include
        );
        if (gameView == null)
        {
            return "ERR GameView not active";
        }

        return gameView.EndTurn(false)
            ? "OK end turn submitted"
            : "ERR EndTurn rejected";
    }

    private static string ListButtons()
    {
        var buttons = Resources.FindObjectsOfTypeAll<Button>();
        var entries = new List<string>();
        for (var index = 0; index < buttons.Length; index++)
        {
            try
            {
                var button = buttons[index];
                if (button == null || !button.gameObject.activeInHierarchy)
                {
                    continue;
                }

                var label = ButtonLabel(button);
                label = label.Replace("|", " ").Replace("\r", " ").Replace("\n", " ");
                entries.Add(
                    $"{button.GetInstanceID()}|{HierarchyPath(button.transform)}|{label}|"
                        + $"{button.IsInteractable()}"
                );
            }
            catch
            {
                // Scene transitions can destroy a button after FindObjectsOfTypeAll
                // returns it. Keep the remaining live controls enumerable.
            }
        }
        return "OK " + string.Join(";", entries);
    }

    private static string ButtonLabel(Button button)
    {
        var textComponents = button.GetComponentsInChildren<TMPro.TMP_Text>(true);
        for (var index = 0; index < textComponents.Length; index++)
        {
            var text = textComponents[index];
            if (
                text != null
                && text.gameObject.activeInHierarchy
                && text.enabled
                && text.transform.name == "text_button"
            )
            {
                return text.text;
            }
        }
        for (var index = 0; index < textComponents.Length; index++)
        {
            var text = textComponents[index];
            if (
                text != null
                && text.gameObject.activeInHierarchy
                && text.enabled
            )
            {
                return text.text;
            }
        }

        var legacyTexts = button.GetComponentsInChildren<Text>(true);
        for (var index = 0; index < legacyTexts.Length; index++)
        {
            var text = legacyTexts[index];
            if (
                text != null
                && text.gameObject.activeInHierarchy
                && text.enabled
            )
            {
                return text.text;
            }
        }
        return "";
    }

    private static readonly string[] OverlayMarkers =
    {
        "vfxdefaultnewcardencountered",
        "cardrevealoverlay",
        "newcardpopup",
        "newcardencountered",
        "cardintro",
        "cardunlock",
        "neverseen",
        "neverseenbefore",
    };

    private static bool HasOverlayMarker(Transform transform)
    {
        var path = HierarchyPath(transform).ToLowerInvariant();
        for (var index = 0; index < OverlayMarkers.Length; index++)
        {
            if (path.Contains(OverlayMarkers[index]))
            {
                return true;
            }
        }
        return false;
    }

    private static List<Transform> OverlayRoots()
    {
        var roots = new List<Transform>();
        var transforms = Resources.FindObjectsOfTypeAll<Transform>();
        for (var index = 0; index < transforms.Length; index++)
        {
            var transform = transforms[index];
            if (
                transform == null
                || !transform.gameObject.activeInHierarchy
                || !HasOverlayMarker(transform)
            )
            {
                continue;
            }
            var parent = transform.parent;
            if (parent != null && HasOverlayMarker(parent))
            {
                continue;
            }
            roots.Add(transform);
        }
        return roots;
    }

    private static string ListOverlays()
    {
        var roots = OverlayRoots();
        var entries = new List<string>();
        for (var index = 0; index < roots.Count; index++)
        {
            entries.Add(
                roots[index].GetInstanceID()
                    + "|"
                    + HierarchyPath(roots[index])
            );
        }
        return "OK " + string.Join(";", entries);
    }

    private static bool ClickScreenPoint(Vector2 screenPoint)
    {
        var eventSystem = EventSystem.current;
        if (eventSystem == null)
        {
            return false;
        }
        var data = new PointerEventData(eventSystem)
        {
            position = screenPoint,
            button = PointerEventData.InputButton.Left,
            clickCount = 1,
        };
        var hits = new Il2CppSystem.Collections.Generic.List<RaycastResult>();
        eventSystem.RaycastAll(data, hits);
        for (var index = 0; index < hits.Count; index++)
        {
            var target = hits[index].gameObject;
            var handler = ExecuteEvents.GetEventHandler<IPointerClickHandler>(
                target
            );
            if (handler == null)
            {
                continue;
            }
            ExecuteEvents.Execute(
                handler,
                data,
                ExecuteEvents.pointerDownHandler
            );
            ExecuteEvents.Execute(
                handler,
                data,
                ExecuteEvents.pointerUpHandler
            );
            ExecuteEvents.Execute(
                handler,
                data,
                ExecuteEvents.pointerClickHandler
            );
            return true;
        }
        return false;
    }

    private static string DismissOverlays()
    {
        var roots = OverlayRoots();
        if (roots.Count == 0)
        {
            return "OK none";
        }
        var root = roots[0];
        var buttons = root.GetComponentsInChildren<Button>(true);
        for (var buttonIndex = 0; buttonIndex < buttons.Length; buttonIndex++)
        {
            var button = buttons[buttonIndex];
            if (
                button != null
                && button.gameObject.activeInHierarchy
                && button.IsInteractable()
            )
            {
                button.onClick.Invoke();
                return "OK button:" + HierarchyPath(button.transform);
            }
        }

        root.gameObject.SendMessage(
            "Close",
            SendMessageOptions.DontRequireReceiver
        );
        root.gameObject.SendMessage(
            "Dismiss",
            SendMessageOptions.DontRequireReceiver
        );
        if (
            ClickScreenPoint(
                new Vector2(Screen.width * 0.5f, Screen.height * 0.5f)
            )
        )
        {
            return "OK raycast:" + HierarchyPath(root);
        }

        // New-card overlays are informational. If the game exposes no
        // clickable handler, hiding the active overlay is the safe fallback.
        root.gameObject.SetActive(false);
        return "OK hidden:" + HierarchyPath(root);
    }

    private static string ListDialogs()
    {
        var widgets = Resources.FindObjectsOfTypeAll<DialogWidget>();
        var entries = new List<string>();
        for (var index = 0; index < widgets.Length; index++)
        {
            var widget = widgets[index];
            if (widget == null || !widget.gameObject.activeInHierarchy)
            {
                continue;
            }

            var buttons = new List<string>();
            var buttonContainer = widget._ButtonContainerTransform;
            if (buttonContainer != null)
            {
                var childButtons =
                    buttonContainer.GetComponentsInChildren<Button>(true);
                for (var buttonIndex = 0; buttonIndex < childButtons.Length; buttonIndex++)
                {
                    var button = childButtons[buttonIndex];
                    if (button == null || !button.gameObject.activeInHierarchy)
                    {
                        continue;
                    }
                    var label = DialogText(button);
                    buttons.Add(
                        $"{button.GetInstanceID()}^{EscapeDialogValue(label)}"
                            + $"^{button.IsInteractable()}"
                    );
                }
            }

            entries.Add(
                $"{widget.GetInstanceID()}|"
                    + $"{EscapeDialogValue(HierarchyPath(widget.transform))}|"
                    + $"{EscapeDialogValue(widget._TitleText?.text ?? "")}|"
                    + $"{EscapeDialogValue(widget._BodyText?.text ?? "")}|"
                    + string.Join(",", buttons)
            );
        }
        return "OK " + string.Join(";;", entries);
    }

    private static string DialogText(Button button)
    {
        return button.GetComponentInChildren<TMPro.TMP_Text>(true)?.text
            ?? button.GetComponentInChildren<Text>(true)?.text
            ?? "";
    }

    private static string EscapeDialogValue(string value)
    {
        return value
            .Replace("|", " ")
            .Replace(";", " ")
            .Replace("^", " ")
            .Replace(",", " ")
            .Replace("\r", " ")
            .Replace("\n", " ");
    }

    private static string ClickButton(int buttonInstanceId)
    {
        var buttons = Resources.FindObjectsOfTypeAll<Button>();
        for (var index = 0; index < buttons.Length; index++)
        {
            var button = buttons[index];
            if (button == null
                || button.GetInstanceID() != buttonInstanceId
                || !button.gameObject.activeInHierarchy)
            {
                continue;
            }
            if (!button.IsInteractable())
            {
                return $"ERR button {buttonInstanceId} is not interactable";
            }
            button.onClick.Invoke();
            return $"OK clicked {buttonInstanceId} {HierarchyPath(button.transform)}";
        }
        return $"ERR button {buttonInstanceId} not found";
    }

    private static string ClickButtonPointer(int buttonInstanceId)
    {
        var buttons = Resources.FindObjectsOfTypeAll<Button>();
        for (var index = 0; index < buttons.Length; index++)
        {
            var button = buttons[index];
            if (button == null
                || button.GetInstanceID() != buttonInstanceId
                || !button.gameObject.activeInHierarchy)
            {
                continue;
            }
            if (!button.IsInteractable())
            {
                return $"ERR button {buttonInstanceId} is not interactable";
            }
            var sdButton = button.GetComponent<SDButton>();
            if (sdButton != null && sdButton._holdEnabled)
            {
                var held = sdButton._OnHeld;
                if (held != null)
                {
                    held.Invoke();
                    return (
                        $"OK held {buttonInstanceId} "
                        + $"{HierarchyPath(button.transform)}"
                    );
                }
            }
            var rect = button.GetComponent<RectTransform>();
            if (EventSystem.current == null)
            {
                return $"ERR button {buttonInstanceId} has no pointer target";
            }
            if (rect != null)
            {
                var canvas = button.GetComponentInParent<Canvas>();
                var camera = canvas != null
                    && canvas.renderMode != RenderMode.ScreenSpaceOverlay
                    ? canvas.worldCamera
                    : null;
                var screenPoint = RectTransformUtility.WorldToScreenPoint(
                    camera,
                    rect.TransformPoint(rect.rect.center)
                );
                if (ClickScreenPoint(screenPoint))
                {
                    return $"OK raycast {buttonInstanceId} {HierarchyPath(button.transform)}";
                }
            }
            var data = new PointerEventData(EventSystem.current)
            {
                position = Vector2.zero,
                button = PointerEventData.InputButton.Left,
                clickCount = 1,
            };
            var handler = ExecuteEvents.GetEventHandler<IPointerClickHandler>(
                button.gameObject
            );
            if (handler != null)
            {
                ExecuteEvents.Execute(
                    handler,
                    data,
                    ExecuteEvents.pointerDownHandler
                );
                ExecuteEvents.Execute(
                    handler,
                    data,
                    ExecuteEvents.pointerUpHandler
                );
                ExecuteEvents.Execute(
                    handler,
                    data,
                    ExecuteEvents.pointerClickHandler
                );
                return $"OK pointer {buttonInstanceId} {HierarchyPath(button.transform)}";
            }
            return $"ERR button {buttonInstanceId} pointer click failed";
        }
        return $"ERR button {buttonInstanceId} not found";
    }

    private static string ButtonScreenPoint(int buttonInstanceId)
    {
        var buttons = Resources.FindObjectsOfTypeAll<Button>();
        for (var index = 0; index < buttons.Length; index++)
        {
            var button = buttons[index];
            if (button == null
                || button.GetInstanceID() != buttonInstanceId
                || !button.gameObject.activeInHierarchy)
            {
                continue;
            }
            var rect = button.GetComponent<RectTransform>();
            if (rect == null)
            {
                return $"ERR button {buttonInstanceId} has no rect";
            }
            var canvas = button.GetComponentInParent<Canvas>();
            var camera = canvas != null
                && canvas.renderMode != RenderMode.ScreenSpaceOverlay
                ? canvas.worldCamera
                : null;
            var point = RectTransformUtility.WorldToScreenPoint(
                camera,
                rect.TransformPoint(rect.rect.center)
            );
            return (
                $"OK {point.x:0.###}|{point.y:0.###}|"
                + $"{Screen.width}|{Screen.height}"
            );
        }
        return $"ERR button {buttonInstanceId} not found";
    }

    private static string ScrollButtonIntoView(int buttonInstanceId)
    {
        var buttons = Resources.FindObjectsOfTypeAll<Button>();
        for (var index = 0; index < buttons.Length; index++)
        {
            var button = buttons[index];
            if (button == null
                || button.GetInstanceID() != buttonInstanceId
                || !button.gameObject.activeInHierarchy)
            {
                continue;
            }
            var scrollRect = button.GetComponentInParent<ScrollRect>();
            var rect = button.transform as RectTransform;
            if (scrollRect == null || rect == null)
            {
                return $"ERR button {buttonInstanceId} has no ScrollRect";
            }
            ScrollRectTo(scrollRect, rect);
            Canvas.ForceUpdateCanvases();
            return $"OK scrolled {buttonInstanceId} {HierarchyPath(button.transform)}";
        }
        return $"ERR button {buttonInstanceId} not found";
    }

    private static void ScrollRectTo(
        ScrollRect scrollRect,
        RectTransform target
    )
    {
        var content = scrollRect.content;
        var viewport = scrollRect.viewport
            ?? scrollRect.GetComponent<RectTransform>();
        if (content == null || viewport == null)
        {
            return;
        }

        var targetWorld = target.TransformPoint(target.rect.center);
        var targetLocal = (Vector2)content.InverseTransformPoint(targetWorld);
        if (scrollRect.vertical)
        {
            var scrollable = Mathf.Max(
                0.001f,
                content.rect.height - viewport.rect.height
            );
            var offset = content.rect.yMax
                - targetLocal.y
                - viewport.rect.height * 0.5f;
            scrollRect.verticalNormalizedPosition = Mathf.Clamp01(
                1f - offset / scrollable
            );
        }
        else if (scrollRect.horizontal)
        {
            var scrollable = Mathf.Max(
                0.001f,
                content.rect.width - viewport.rect.width
            );
            var offset = targetLocal.x
                - content.rect.xMin
                - viewport.rect.width * 0.5f;
            scrollRect.horizontalNormalizedPosition = Mathf.Clamp01(
                1f - offset / scrollable
            );
        }
    }

    private static string ClickButtonByPath(string pathQuery)
    {
        var buttons = Resources.FindObjectsOfTypeAll<Button>();
        for (var index = 0; index < buttons.Length; index++)
        {
            var button = buttons[index];
            if (button == null || !button.gameObject.activeInHierarchy)
            {
                continue;
            }
            var path = HierarchyPath(button.transform);
            if (path.IndexOf(pathQuery, StringComparison.OrdinalIgnoreCase) < 0)
            {
                continue;
            }
            if (!button.IsInteractable())
            {
                return $"ERR button path matched but is not interactable: {path}";
            }
            button.onClick.Invoke();
            return $"OK clicked {button.GetInstanceID()} {path}";
        }
        return $"ERR button path not found: {pathQuery}";
    }

    private static string ClickUiByPath(string pathQuery)
    {
        var buttons = Resources.FindObjectsOfTypeAll<Button>();
        for (var index = 0; index < buttons.Length; index++)
        {
            var button = buttons[index];
            if (button == null || !button.gameObject.activeInHierarchy)
            {
                continue;
            }
            var path = HierarchyPath(button.transform);
            if (path.IndexOf(pathQuery, StringComparison.OrdinalIgnoreCase) < 0)
            {
                continue;
            }
            if (!button.IsInteractable())
            {
                return $"ERR UI matched but is not interactable: {path}";
            }
            button.onClick.Invoke();
            return $"OK clicked {button.GetInstanceID()} {path}";
        }

        var toggles = Resources.FindObjectsOfTypeAll<Toggle>();
        for (var index = 0; index < toggles.Length; index++)
        {
            var toggle = toggles[index];
            if (toggle == null || !toggle.gameObject.activeInHierarchy)
            {
                continue;
            }
            var path = HierarchyPath(toggle.transform);
            if (path.IndexOf(pathQuery, StringComparison.OrdinalIgnoreCase) < 0)
            {
                continue;
            }
            if (!toggle.IsInteractable())
            {
                return $"ERR UI matched but is not interactable: {path}";
            }
            toggle.isOn = true;
            return $"OK toggled {toggle.GetInstanceID()} {path}";
        }
        return $"ERR UI path not found: {pathQuery}";
    }

    private static string BattlePassCaches()
    {
        var entries = new List<object>();
        var views = Resources.FindObjectsOfTypeAll<BattlePassLevelView>();
        for (var index = 0; index < views.Length; index++)
        {
            var view = views[index];
            if (
                view == null
                || !view.gameObject.activeInHierarchy
                || view._Button == null
                || view._claimed
                || view._isLocked
                || !view._isClaimable
                || !view._Button.IsInteractable()
            )
            {
                continue;
            }
            entries.Add(
                new
                {
                    button_id = view._Button.GetInstanceID(),
                    level = view._level,
                    path = HierarchyPath(view.transform),
                }
            );
        }
        return "OK " + JsonSerializer.Serialize(entries);
    }

    private static string DescribeCardShop()
    {
        var typedOffers = new List<object>();
        var typedViews =
            Resources.FindObjectsOfTypeAll<BaseCardShopModuleItemView>();
        for (var index = 0; index < typedViews.Length; index++)
        {
            var view = typedViews[index];
            if (
                view == null
                || !view.gameObject.activeInHierarchy
            )
            {
                continue;
            }
            var item = view.CardShopModuleItem;
            var provider = view.CardShopModuleItemDataProvider;
            var cardReward = item?.RewardData?.TryCast<CardRewardData>();
            var card = cardReward?.Card;
            var pinButton = view._PinButtonUnlocked?
                .GetComponentInChildren<Button>(true);
            typedOffers.Add(
                new
                {
                    path = HierarchyPath(view.transform),
                    item_state_guid = item?.ItemStateGuid ?? "",
                    item_def_id = item?.DefId.Key ?? "",
                    item_type = item?.ItemType.Key ?? "",
                    shop_id = item?.ShopId ?? "",
                    purchased = item?.Purchased ?? false,
                    frozen = item?.Frozen ?? false,
                    freezable = item?.IsFreezable ?? false,
                    is_pinned = provider?.IsPinned?.Value ?? false,
                    is_pinnable = provider?.IsPinnable?.Value ?? false,
                    currency_cost = item?.CurrencyCost ?? 0,
                    card_def_id = card?.CardDefId.Key ?? "",
                    art_variant_id = card?.ArtVariantDefId.Key ?? "",
                    is_card_reward = cardReward != null,
                    reward_data_type =
                        item?.RewardData?.GetType().Name ?? "",
                    title_key = item?.TitleLocalizationKey ?? "",
                    pin_button = view._PinButtonUnlocked != null
                        && view._PinButtonUnlocked.gameObject.activeInHierarchy
                        ? HierarchyPath(
                            view._PinButtonUnlocked.transform
                        )
                        : "",
                    pin_button_id = pinButton != null
                        ? pinButton.GetInstanceID()
                        : 0,
                }
            );
        }
        if (typedOffers.Count > 0)
        {
            return "OK " + JsonSerializer.Serialize(typedOffers);
        }
        var transforms = Resources.FindObjectsOfTypeAll<Transform>();
        var offers = new List<object>();
        for (var index = 0; index < transforms.Length; index++)
        {
            var item = transforms[index];
            if (
                item == null
                || !item.gameObject.activeInHierarchy
                || !item.name.StartsWith(
                    "DefaultCardShopModuleItemView",
                    StringComparison.OrdinalIgnoreCase
                )
            )
            {
                continue;
            }
            var path = HierarchyPath(item);
            if (
                path.IndexOf(
                    "MyCardsShopModuleView",
                    StringComparison.OrdinalIgnoreCase
                ) < 0
                || path.IndexOf(
                    "DefaultCardShopModuleItemView",
                    StringComparison.OrdinalIgnoreCase
                ) < 0
            )
            {
                continue;
            }

            var texts = item
                .GetComponentsInChildren<TMPro.TMP_Text>(true)
                .Where(
                    text =>
                        text != null
                        && text.gameObject.activeInHierarchy
                        && text.enabled
                        && !string.IsNullOrWhiteSpace(text.text)
                )
                .Select(text => text.text)
                .Distinct()
                .ToList();
            var buttons = item
                .GetComponentsInChildren<Button>(true)
                .Where(
                    button =>
                        button != null
                        && button.gameObject.activeInHierarchy
                )
                .Select(
                    button => new
                    {
                        instance_id = button.GetInstanceID(),
                        path = HierarchyPath(button.transform),
                        label = ButtonLabel(button),
                        interactable = button.IsInteractable(),
                    }
                )
                .ToList();
            var images = new List<object>();
            var imageComponents = item
                .GetComponentsInChildren<UnityEngine.UI.Image>(true);
            for (var imageIndex = 0; imageIndex < imageComponents.Length; imageIndex++)
            {
                var image = imageComponents[imageIndex];
                if (
                    image == null
                    || !image.gameObject.activeInHierarchy
                )
                {
                    continue;
                }
                images.Add(
                    new
                    {
                        path = HierarchyPath(image.transform),
                        sprite = image.sprite != null
                            ? image.sprite.name
                            : "",
                        texture = image.material != null
                            && image.material.mainTexture != null
                            ? image.material.mainTexture.name
                            : "",
                    }
                );
            }
            var renderers = new List<object>();
            var rendererComponents =
                item.GetComponentsInChildren<Renderer>(true);
            for (var rendererIndex = 0; rendererIndex < rendererComponents.Length; rendererIndex++)
            {
                var renderer = rendererComponents[rendererIndex];
                if (
                    renderer == null
                    || !renderer.gameObject.activeInHierarchy
                )
                {
                    continue;
                }
                var material = renderer.sharedMaterial;
                renderers.Add(
                    new
                    {
                        path = HierarchyPath(renderer.transform),
                        material = material != null ? material.name : "",
                        texture = material != null
                            && material.mainTexture != null
                            ? material.mainTexture.name
                            : "",
                    }
                );
            }
            var componentTypes = item
                .GetComponentsInChildren<Component>(true)
                .Where(component => component != null)
                .Select(component => component.GetType().Name)
                .Distinct()
                .ToList();
            offers.Add(
                new
                {
                    path,
                    texts,
                    buttons,
                    images,
                    renderers,
                    component_types = componentTypes,
                }
            );
        }
        return "OK " + JsonSerializer.Serialize(offers);
    }

    private static string ListMissionClaims()
    {
        var buttons = Resources.FindObjectsOfTypeAll<Button>();
        var entries = new List<string>();
        for (var index = 0; index < buttons.Length; index++)
        {
            var button = buttons[index];
            if (
                button == null
                || !button.gameObject.activeInHierarchy
                || !button.IsInteractable()
            )
            {
                continue;
            }
            var path = HierarchyPath(button.transform);
            if (
                path.IndexOf("MissionScreen", StringComparison.OrdinalIgnoreCase)
                < 0
            )
            {
                continue;
            }

            var isMissionTile =
                (
                    path.IndexOf(
                        "tile_mission_battlepass",
                        StringComparison.OrdinalIgnoreCase
                    ) >= 0
                    || path.IndexOf(
                        "tile_base",
                        StringComparison.OrdinalIgnoreCase
                    ) >= 0
                )
                && HasActiveDescendant(button, "img_check_completed");
            var isWeeklyMilestone =
                path.IndexOf(
                    "ReactiveWeeklyMissionGroupView",
                    StringComparison.OrdinalIgnoreCase
                ) >= 0
                && path.IndexOf(
                    "RewardsAnchor",
                    StringComparison.OrdinalIgnoreCase
                ) >= 0
                && IsWeeklyMilestoneClaimable(button);
            if (!isMissionTile && !isWeeklyMilestone)
            {
                continue;
            }

            entries.Add(
                $"{button.GetInstanceID()}|{path}|true"
            );
        }
        return "OK " + string.Join(";", entries);
    }

    private static string ListCollectionClaims()
    {
        var cells = Resources.FindObjectsOfTypeAll<CollectionScoreRoadCellView>();
        var entries = new List<(int Index, string Entry)>();
        for (var index = 0; index < cells.Length; index++)
        {
            var cell = cells[index];
            if (cell == null || !cell.gameObject.activeInHierarchy)
            {
                continue;
            }
            var rewardView = cell._CollectionScoreRoadRewardView;
            var state = rewardView?._collectionRoadCellState;
            var button = rewardView?._Button;
            if (
                state == null
                || button == null
                || !button.gameObject.activeInHierarchy
            )
            {
                continue;
            }
            var path = HierarchyPath(button.transform)
                .Replace("|", " ")
                .Replace(";", " ");
            entries.Add(
                (
                    cell.Index,
                    $"{button.GetInstanceID()}|{cell.Index}|"
                        + $"{state.Claimed}|{state.Claimable}|{path}"
                )
            );
        }
        entries.Sort((left, right) => left.Index.CompareTo(right.Index));
        return "OK " + string.Join(
            ";",
            entries.Select(item => item.Entry)
        );
    }

    private static CollectionScoreRoadScrollerController?
        FindActiveCollectionScroller()
    {
        var controllers =
            Resources.FindObjectsOfTypeAll<
                CollectionScoreRoadScrollerController
            >();
        for (var index = 0; index < controllers.Length; index++)
        {
            var controller = controllers[index];
            if (
                controller != null
                && controller.gameObject.activeInHierarchy
                && controller._EnhancedScroller != null
                && controller._EnhancedScroller.NumberOfCells > 0
            )
            {
                return controller;
            }
        }
        return null;
    }

    private static string ListCollectionTargets()
    {
        var controller = FindActiveCollectionScroller();
        if (controller == null)
        {
            return "ERR active collection scroller not found";
        }
        var dataController = controller._dataController;
        if (dataController == null)
        {
            return "ERR collection data controller not found";
        }
        var scroller = controller._EnhancedScroller;
        var entries = new List<string>();
        for (var dataIndex = 0; dataIndex < scroller.NumberOfCells; dataIndex++)
        {
            var state = dataController.GetCellState(dataIndex);
            if (state == null || !state.Claimable || state.Claimed)
            {
                continue;
            }
            var identity = dataController.GetCellIdentity(dataIndex);
            var rewardIndex = identity == null
                ? dataIndex
                : identity.DefIndex;
            entries.Add(
                $"{dataIndex}|{rewardIndex}|"
                    + $"{state.Claimed}|{state.Claimable}"
            );
        }
        return "OK " + string.Join(";", entries);
    }

    private static string ScrollCollectionTo(int dataIndex)
    {
        var controller = FindActiveCollectionScroller();
        if (controller == null)
        {
            return "ERR active collection scroller not found";
        }
        var scroller = controller._EnhancedScroller;
        if (dataIndex < 0 || dataIndex >= scroller.NumberOfCells)
        {
            return (
                $"ERR collection index out of range "
                + $"0..{scroller.NumberOfCells - 1}"
            );
        }
        scroller.JumpToDataIndex(dataIndex);
        Canvas.ForceUpdateCanvases();
        return (
            $"OK scrolled collection to {dataIndex} "
            + $"of {scroller.NumberOfCells}"
        );
    }

    private static string DescribeMissionControls()
    {
        var buttons = Resources.FindObjectsOfTypeAll<Button>();
        var entries = new List<string>();
        for (var index = 0; index < buttons.Length; index++)
        {
            var button = buttons[index];
            if (
                button == null
                || !button.gameObject.activeInHierarchy
            )
            {
                continue;
            }
            var path = HierarchyPath(button.transform);
            if (
                path.IndexOf("MissionScreen", StringComparison.OrdinalIgnoreCase)
                < 0
            )
            {
                continue;
            }
            var isMissionTile =
                path.IndexOf(
                    "tile_mission_battlepass",
                    StringComparison.OrdinalIgnoreCase
                ) >= 0
                || path.IndexOf(
                    "tile_base",
                    StringComparison.OrdinalIgnoreCase
                ) >= 0;
            var isChapterTile =
                path.IndexOf(
                    "tile_chapter_base",
                    StringComparison.OrdinalIgnoreCase
                ) >= 0;
            var isWeeklyMilestone =
                path.IndexOf(
                    "ReactiveWeeklyMissionGroupView",
                    StringComparison.OrdinalIgnoreCase
                ) >= 0
                && path.IndexOf(
                    "RewardsAnchor",
                    StringComparison.OrdinalIgnoreCase
                ) >= 0;
            if (!isMissionTile && !isWeeklyMilestone && !isChapterTile)
            {
                continue;
            }

            var texts = new List<string>();
            var textComponents =
                button.GetComponentsInChildren<TMPro.TMP_Text>(true);
            for (var textIndex = 0; textIndex < textComponents.Length; textIndex++)
            {
                var text = textComponents[textIndex];
                if (
                    text == null
                    || !text.gameObject.activeInHierarchy
                    || !text.enabled
                    || string.IsNullOrWhiteSpace(text.text)
                )
                {
                    continue;
                }
                texts.Add(EscapeMissionValue(text.text));
            }

            var nodeRoot = button.transform;
            if (isWeeklyMilestone)
            {
                nodeRoot =
                    FindMilestoneRoot(button.transform) ?? button.transform;
            }

            var nodes = new List<string>();
            var descendants = nodeRoot.GetComponentsInChildren<Transform>(true);
            for (
                var nodeIndex = 0;
                nodeIndex < descendants.Length && nodes.Count < 120;
                nodeIndex++
            )
            {
                var node = descendants[nodeIndex];
                if (
                    node == null
                    || !node.gameObject.activeInHierarchy
                )
                {
                    continue;
                }
                nodes.Add(EscapeMissionValue(node.name));
            }
            if (isWeeklyMilestone)
            {
                var milestoneCell =
                    nodeRoot.GetComponent<MilestoneCellView>();
                var provider = milestoneCell?.DataProvider;
                if (provider != null)
                {
                    nodes.Add(
                        $"MilestoneState:claimable="
                            + $"{provider.IsRewardClaimable()}:"
                            + $"claimed={provider.IsRewardClaimed()}"
                    );
                }
            }

            entries.Add(
                $"{button.GetInstanceID()}|"
                    + $"{EscapeMissionValue(path)}|"
                    + $"{EscapeMissionValue(ButtonLabel(button))}|"
                    + $"{button.IsInteractable()}|"
                    + $"{string.Join("~", texts)}|"
                    + $"{string.Join("~", nodes)}"
            );
        }
        return "OK " + string.Join(";;", entries);
    }

    private static T? FindFirstObject<T>() where T : UnityEngine.Object
    {
        var objects = Resources.FindObjectsOfTypeAll<T>();
        for (var index = 0; index < objects.Length; index++)
        {
            if (objects[index] != null)
            {
                return objects[index];
            }
        }
        return null;
    }

    private static ClanManager? FindClanManager()
    {
        return FindFirstObject<ClanManager>();
    }

    private static CollectionManager? FindCollectionManager()
    {
        return FindFirstObject<CollectionManager>();
    }

    private static PlayManager? FindPlayManager()
    {
        return FindFirstObject<PlayManager>();
    }

    private static int BountyPoints(
        ClanManager clan,
        string defId,
        string difficulty
    )
    {
        if (string.IsNullOrWhiteSpace(defId))
        {
            return 0;
        }
        try
        {
            var registry = clan.MissionManager?._defRegistry.Value;
            if (registry == null)
            {
                return 0;
            }
            var missionDef = registry.Get(
                new Id<MissionDef>(defId)
            );
            if (missionDef == null)
            {
                return 0;
            }
            var rewardDef = registry.Get(
                missionDef.MissionRewardDefId
            );
            return rewardDef?.RewardCollection?.TotalBountyPoints ?? 0;
        }
        catch (Exception)
        {
            return 0;
        }
    }

    private static Dictionary<string, object?> MissionParameters(
        MissionGoal.ParameterData? parameters
    )
    {
        var result = new Dictionary<string, object?>();
        if (parameters == null)
        {
            return result;
        }
        void AddId(string name, Id<CubeDef.CardDef>? value)
        {
            var key = value?.Key;
            if (!string.IsNullOrWhiteSpace(key))
            {
                result[name] = key;
            }
        }
        result["HighPower"] = parameters.HighPower;
        result["LowPower"] = parameters.LowPower;
        result["TotalPower"] = parameters.TotalPower;
        result["TotalEnergy"] = parameters.TotalEnergy;
        result["DestroyCardsThreshold"] = parameters.DestroyCardsThreshold;
        result["DiscardCardsThreshold"] = parameters.DiscardCardsThreshold;
        result["MovedCardsThreshold"] = parameters.MovedCardsThreshold;
        result["CardCount"] = parameters.CardCount;
        result["CardCost"] = parameters.CardCost;
        result["CubeCount"] = parameters.CubeCount;
        result["NoProgressOnLoss"] = parameters.NoProgressOnLoss;
        result["IsKnownCardDefId"] = parameters.IsKnownCardDefId;
        result["IsKnownCardDefId2"] = parameters.IsKnownCardDefId2;
        AddId("CardDefId", parameters.CardDefId);
        AddId("CardDefId2", parameters.CardDefId2);
        var missionGroup = parameters.MissionGroupDefId?.Key;
        if (!string.IsNullOrWhiteSpace(missionGroup))
        {
            result["MissionGroupDefId"] = missionGroup;
        }
        return result;
    }

    private static Dictionary<string, object?> OfferedBounty(
        ClanManager clan,
        Mission mission
    )
    {
        var defId = mission.MissionDefId?.Key ?? "";
        var difficulty = mission.MissionDifficulty?.Key ?? "";
        return new Dictionary<string, object?>
        {
            ["mission_id"] = mission.Id ?? "",
            ["def_id"] = defId,
            ["difficulty"] = difficulty,
            ["required_progress"] = mission.RequiredProgress,
            ["current_progress"] = mission.CurrentProgress,
            ["reward_points"] = BountyPoints(clan, defId, difficulty),
            ["base_reward_points"] = BountyPoints(
                clan,
                defId,
                difficulty
            ),
            ["reward_scalar"] = mission.RewardScalar,
            ["custom_parameters"] = MissionParameters(
                mission.CustomParameters
            ),
            ["claimed"] = false,
            ["can_claim"] = false,
            ["in_progress"] = false,
        };
    }

    private static Dictionary<string, object?> ActiveBounty(
        ClanManager clan,
        ObservableMission observable
    )
    {
        var mission = observable.Mission.Value;
        var defId = mission?.MissionDefId?.Key
            ?? observable.MissionDefKey.Value;
        return new Dictionary<string, object?>
        {
            ["mission_id"] = mission?.Id ?? "",
            ["def_id"] = defId ?? "",
            ["difficulty"] = mission?.MissionDifficulty?.Key
                ?? observable.MissionDifficulty.Value?.Key
                ?? "",
            ["required_progress"] = observable.RequiredProgress.Value,
            ["current_progress"] = observable.CurrentProgress.Value,
            ["reward_points"] = observable.RewardBountyPoints.Value,
            ["base_reward_points"] = BountyPoints(
                clan,
                defId ?? "",
                mission?.MissionDifficulty?.Key
                    ?? observable.MissionDifficulty.Value?.Key
                    ?? ""
            ),
            ["reward_scalar"] = mission?.RewardScalar ?? 0.0f,
            ["custom_parameters"] = MissionParameters(
                mission?.CustomParameters
            ),
            ["claimed"] = observable.Claimed.Value,
            ["can_claim"] = observable.CanClaim.Value,
            ["in_progress"] = observable.InProgress.Value,
        };
    }

    private static string ClanBountyState()
    {
        var clan = FindClanManager();
        if (clan == null)
        {
            return "ERR ClanManager not available";
        }
        var offers = new List<Dictionary<string, object?>>();
        var available = clan.ServerState?.BountyState?.AvailableMissions;
        if (available != null)
        {
            for (var index = 0; index < available.Count; index++)
            {
                var mission = available[index];
                if (mission != null)
                {
                    offers.Add(OfferedBounty(clan, mission));
                }
            }
        }

        var active = new List<Dictionary<string, object?>>();
        var missionProvider = clan.MissionDataProvider;
        var clanMissions = missionProvider?.ClanMissionList;
        if (clanMissions != null)
        {
            for (var index = 0; index < clanMissions.Count; index++)
            {
                var mission = clanMissions[index];
                if (mission != null)
                {
                    active.Add(ActiveBounty(clan, mission));
                }
            }
        }
        return "OK " + JsonSerializer.Serialize(
            new
            {
                offers,
                active,
                can_accept = missionProvider?.CanAcceptClanMission.Value ?? false,
            }
        );
    }

    private static CustomGameEventDataProvider? FindCustomGameEventProvider()
    {
        var views = Resources.FindObjectsOfTypeAll<CustomGameModeView>();
        for (var index = 0; index < views.Length; index++)
        {
            var view = views[index];
            if (view == null || !view.gameObject.activeInHierarchy)
            {
                continue;
            }
            var provider = view._eventDataProvider;
            if (provider != null)
            {
                return provider;
            }
        }
        return null;
    }

    private static Dictionary<string, object?> TeamClashMissionPayload(
        ObservableMission observable
    )
    {
        var mission = observable.Mission.Value;
        var defId = mission?.MissionDefId?.Key
            ?? observable.MissionDefKey.Value
            ?? "";
        var parameters = mission?.CustomParameters;
        return new Dictionary<string, object?>
        {
            ["mission_id"] = mission?.Id
                ?? observable.Id.Value
                ?? "",
            ["def_id"] = defId,
            ["current_progress"] = observable.CurrentProgress.Value,
            ["required_progress"] = observable.RequiredProgress.Value,
            ["fulfilled"] = observable.Fulfilled.Value,
            ["claimed"] = observable.Claimed.Value,
            ["can_claim"] = observable.CanClaim.Value,
            ["reward_custom_game_currency"] =
                observable.RewardCustomGameCurrency.Value,
            ["deck_group_id"] =
                parameters?.DeckGroupDefId?.Key ?? "",
            ["faction_id"] =
                parameters?.FactionDefId?.Key ?? "",
        };
    }

    private static string TeamClashState()
    {
        var provider = FindCustomGameEventProvider();
        if (provider == null)
        {
            return "OK " + JsonSerializer.Serialize(
                new
                {
                    available = false,
                    event_name = "",
                    tickets = 0,
                    ticket_cost = 1,
                    has_enough_tickets = false,
                    equipped_deck_group = "",
                    equipped_deck_id = "",
                    missions = Array.Empty<object>(),
                    deck_groups = Array.Empty<object>(),
                }
            );
        }

        var missions = new List<Dictionary<string, object?>>();
        if (provider.TryGetObservableMissionGroup(out var missionGroup))
        {
            var mainMissions = missionGroup?.MainMissions;
            if (mainMissions != null)
            {
                for (var index = 0; index < mainMissions.Count; index++)
                {
                    var observable = mainMissions[index];
                    if (observable != null)
                    {
                        missions.Add(TeamClashMissionPayload(observable));
                    }
                }
            }
            var subMissions = missionGroup?.SubMissions;
            if (subMissions != null)
            {
                for (var index = 0; index < subMissions.Count; index++)
                {
                    var observable = subMissions[index];
                    if (observable != null)
                    {
                        missions.Add(TeamClashMissionPayload(observable));
                    }
                }
            }
        }

        var deckGroupPayloads = new List<Dictionary<string, object?>>();
        var groupsProvider = provider.DeckGroups.Value;
        var deckGroups = groupsProvider?.DeckGroups;
        if (deckGroups != null)
        {
            for (var index = 0; index < deckGroups.Count; index++)
            {
                var group = deckGroups[index];
                if (group == null)
                {
                    continue;
                }
                var slots = new List<Dictionary<string, object?>>();
                var groupSlots = group.DeckSlots;
                if (groupSlots != null)
                {
                    var groupEquippedDeckId =
                        group.EquippedDeckId.Value ?? "";
                    for (var slotIndex = 0;
                        slotIndex < groupSlots.Count;
                        slotIndex++)
                    {
                        var slot = groupSlots[slotIndex];
                        if (slot == null)
                        {
                            continue;
                        }
                        var slotId = slot.DeckSlotDefId.Value?.Key ?? "";
                        var deckId = slot.DeckId.Value ?? "";
                        slots.Add(
                            new Dictionary<string, object?>
                            {
                                ["deck_slot_id"] = slotId,
                                ["deck_id"] = deckId,
                                ["selected"] =
                                    deckId == groupEquippedDeckId
                                    || slotId
                                        .IndexOf(
                                            "prebuilt",
                                            StringComparison.OrdinalIgnoreCase
                                        ) >= 0
                                        && groupEquippedDeckId.Length == 0,
                                ["is_prebuilt"] =
                                    slotId
                                        .IndexOf(
                                            "prebuilt",
                                            StringComparison.OrdinalIgnoreCase
                                        ) >= 0
                                    || slotId
                                        .IndexOf(
                                            "precon",
                                            StringComparison.OrdinalIgnoreCase
                                        ) >= 0,
                            }
                        );
                    }
                }
                deckGroupPayloads.Add(
                    new Dictionary<string, object?>
                    {
                        ["def_id"] = group.DefId.Value?.Key ?? "",
                        ["faction_id"] =
                            group.Faction.Value?.Key ?? "",
                        ["equipped_deck_id"] =
                            group.EquippedDeckId.Value ?? "",
                        ["slots"] = slots,
                    }
                );
            }
        }

        var milestonePayloads = new List<Dictionary<string, object?>>();
        var milestoneProviders = provider.MilestoneDataProviders;
        if (milestoneProviders != null)
        {
            for (var index = 0; index < milestoneProviders.Count; index++)
            {
                var milestone = milestoneProviders[index];
                if (milestone == null)
                {
                    continue;
                }
                milestonePayloads.Add(
                    new Dictionary<string, object?>
                    {
                        ["index"] = milestone.Index.Value,
                        ["reward_id"] =
                            milestone.MilestoneRewardId.Value?.Key ?? "",
                        ["claimable"] = milestone.Claimable.Value,
                        ["claimed"] = milestone.Claimed.Value,
                        ["requirement_amount"] =
                            milestone.RequirementAmount.Value,
                        ["milestone_level"] =
                            milestone.MilestoneLevel.Value,
                    }
                );
            }
        }
        var rewardTrackOpen = false;
        var rewardTracks =
            Resources.FindObjectsOfTypeAll<CustomGameMilestoneTrackView>();
        for (var index = 0; index < rewardTracks.Length; index++)
        {
            var track = rewardTracks[index];
            if (track != null && track.gameObject.activeInHierarchy)
            {
                rewardTrackOpen = true;
                break;
            }
        }

        var ticketProvider = provider._ticketedEntryDataProvider;
        var tickets = 0L;
        var ticketCost = 1L;
        var hasEnoughTickets = false;
        var ticketResolved = false;
        var walletTicketCurrencies =
            provider._walletDataProvider?.TicketCurrencies.Value;
        var eventName = provider.EventName.Value ?? "";
        if (provider.TryGetEventTicketCurrencyDef(out var eventTicketDef))
        {
            ticketCost = Math.Max(
                1L,
                eventTicketDef?.TicketsPerGame ?? 1
            );
            var ticketDefId =
                eventTicketDef?.TicketCurrencyDefId?.Key ?? "";
            if (walletTicketCurrencies != null)
            {
                foreach (var pair in walletTicketCurrencies)
                {
                    if (
                        pair.Key?.Key == ticketDefId
                        || (
                            eventName.Length > 0
                            && pair.Value?.EventId == eventName
                        )
                    )
                    {
                        tickets =
                            pair.Value?.GetCurrentCurrencyAmount() ?? 0L;
                        ticketResolved = true;
                        break;
                    }
                }
            }
        }
        if (
            !ticketResolved
            && ticketProvider != null
            && ticketProvider.TryGetTicketCurrency(out var ticket)
            && ticket != null
        )
        {
            tickets = ticket.GetCurrentCurrencyAmount();
            ticketCost = Math.Max(
                1L,
                ticketProvider.TicketCost.Value
            );
            ticketResolved = true;
        }
        if (ticketResolved)
        {
            hasEnoughTickets = tickets >= ticketCost;
        }
        var equippedGroupId =
            groupsProvider?.EquippedDeckGroupId.Value?.Key ?? "";
        var equippedDeckId = "";
        if (
            deckGroups != null
            && equippedGroupId.Length > 0
        )
        {
            for (var index = 0; index < deckGroups.Count; index++)
            {
                var group = deckGroups[index];
                if (group?.DefId.Value?.Key == equippedGroupId)
                {
                    equippedDeckId =
                        group.EquippedDeckId.Value ?? "";
                    break;
                }
            }
        }

        return "OK " + JsonSerializer.Serialize(
            new Dictionary<string, object?>
            {
                ["available"] = true,
                ["event_name"] =
                    eventName,
                ["tickets"] = tickets,
                ["ticket_cost"] = ticketCost,
                ["has_enough_tickets"] = hasEnoughTickets,
                ["equipped_deck_group"] = equippedGroupId,
                ["equipped_deck_id"] = equippedDeckId,
                ["missions"] = missions,
                ["deck_groups"] = deckGroupPayloads,
                ["milestones"] = milestonePayloads,
                ["reward_track_open"] = rewardTrackOpen,
            }
        );
    }

    private static ObservableMission? FindTeamClashMission(
        CustomGameEventDataProvider provider,
        string missionId
    )
    {
        if (!provider.TryGetObservableMissionGroup(out var missionGroup))
        {
            return null;
        }
        var lists = new[]
        {
            missionGroup?.SubMissions,
            missionGroup?.MainMissions,
        };
        for (var listIndex = 0; listIndex < lists.Length; listIndex++)
        {
            var missions = lists[listIndex];
            if (missions == null)
            {
                continue;
            }
            for (var index = 0; index < missions.Count; index++)
            {
                var observable = missions[index];
                var mission = observable?.Mission.Value;
                if (
                    mission != null
                    && (
                        mission.Id == missionId
                        || observable?.Id.Value == missionId
                    )
                )
                {
                    return observable;
                }
            }
        }
        return null;
    }

    private static string ClaimTeamClashMission(string missionId)
    {
        var provider = FindCustomGameEventProvider();
        if (provider == null)
        {
            return "ERR Team Clash event provider not available";
        }
        var observable = FindTeamClashMission(provider, missionId);
        if (observable == null)
        {
            return $"ERR Team Clash mission {missionId} not found";
        }
        if (observable.Claimed.Value)
        {
            return $"OK already claimed {missionId}";
        }
        if (!observable.Fulfilled.Value)
        {
            return $"ERR Team Clash mission {missionId} is not complete";
        }
        if (!observable.CanClaim.Value)
        {
            return $"ERR Team Clash mission {missionId} is not claimable yet";
        }
        observable.ClaimReward();
        return $"OK claiming {missionId}";
    }

    private static string ClaimTeamClashReward(int milestoneIndex)
    {
        var cells = Resources.FindObjectsOfTypeAll<MilestoneCellView>();
        for (var index = 0; index < cells.Length; index++)
        {
            var cell = cells[index];
            if (cell == null || !cell.gameObject.activeInHierarchy)
            {
                continue;
            }
            var data = cell.DataProvider;
            if (
                data == null
                || data.Index.Value != milestoneIndex
            )
            {
                continue;
            }
            if (data.Claimed.Value)
            {
                return $"OK already claimed reward {milestoneIndex}";
            }
            if (!data.Claimable.Value)
            {
                return
                    $"ERR Team Clash reward {milestoneIndex} is not claimable";
            }
            Button? rewardButton = null;
            var cellButtons = cell.GetComponentsInChildren<Button>(true);
            for (
                var buttonIndex = 0;
                buttonIndex < cellButtons.Length;
                buttonIndex++
            )
            {
                var button = cellButtons[buttonIndex];
                if (
                    button == null
                    || !button.gameObject.activeInHierarchy
                    || !button.IsInteractable()
                )
                {
                    continue;
                }
                var path = HierarchyPath(button.transform);
                if (
                    path.IndexOf(
                        "RewardsAnchor",
                        StringComparison.OrdinalIgnoreCase
                    ) >= 0
                )
                {
                    rewardButton = button;
                    break;
                }
                rewardButton ??= button;
            }
            if (rewardButton == null)
            {
                return (
                    $"ERR Team Clash reward {milestoneIndex} "
                    + "has no interactive reward button"
                );
            }
            rewardButton.onClick.Invoke();
            return (
                $"OK clicking reward {milestoneIndex} "
                + HierarchyPath(rewardButton.transform)
            );
        }
        return
            $"ERR Team Clash reward {milestoneIndex} cell is not ready";
    }

    private static string CloseTeamClashRewardTrack()
    {
        var tracks =
            Resources.FindObjectsOfTypeAll<CustomGameMilestoneTrackView>();
        for (var index = 0; index < tracks.Length; index++)
        {
            var track = tracks[index];
            if (track == null || !track.gameObject.activeInHierarchy)
            {
                continue;
            }
            track.Close();
            return "OK closing Team Clash reward track";
        }
        return "OK Team Clash reward track already closed";
    }

    private static string SelectTeamClashGroup(string targetGroup)
    {
        if (targetGroup.Length == 0)
        {
            return "ERR Team Clash deck group is empty";
        }
        var loaders =
            Resources.FindObjectsOfTypeAll<
                DeckGroupSelectableButtonLoaderView
            >();
        for (var index = 0; index < loaders.Length; index++)
        {
            var loader = loaders[index];
            if (loader == null || !loader.gameObject.activeInHierarchy)
            {
                continue;
            }
            var groupId =
                loader._deckGroup?.DefId.Value?.Key ?? "";
            if (groupId != targetGroup)
            {
                continue;
            }
            loader.Select();
            return $"OK selected Team Clash group {groupId}";
        }
        return "ERR Team Clash deck selection dialog is not open";
    }

    private static string SelectTeamClashDeck(string targetGroup)
    {
        var provider = FindCustomGameEventProvider();
        if (provider == null)
        {
            return "ERR Team Clash event provider not available";
        }
        if (targetGroup.Length == 0)
        {
            return "ERR Team Clash deck group is empty";
        }
        var groups = provider.DeckGroups.Value?.DeckGroups;
        var targetDeckId = "";
        if (groups != null)
        {
            for (var index = 0; index < groups.Count; index++)
            {
                var group = groups[index];
                if (group?.DefId.Value?.Key != targetGroup)
                {
                    continue;
                }
                var slots = group.DeckSlots;
                if (slots == null)
                {
                    break;
                }
                for (var slotIndex = 0;
                    slotIndex < slots.Count;
                    slotIndex++)
                {
                    var slotId =
                        slots[slotIndex]?.DeckSlotDefId.Value?.Key ?? "";
                    if (
                        slotId.IndexOf(
                            "Precon",
                            StringComparison.OrdinalIgnoreCase
                        ) >= 0
                        || slotId.IndexOf(
                            "Prebuilt",
                            StringComparison.OrdinalIgnoreCase
                        ) >= 0
                    )
                    {
                        targetDeckId =
                            slots[slotIndex]?.DeckId.Value ?? "";
                        break;
                    }
                }
                break;
            }
        }
        if (targetDeckId.Length == 0)
        {
            return $"ERR Team Clash group {targetGroup} has no prebuilt deck";
        }
        var tabs = Resources.FindObjectsOfTypeAll<DeckTabView>();
        for (var index = 0; index < tabs.Length; index++)
        {
            var tab = tabs[index];
            if (
                tab == null
                || !tab.gameObject.activeInHierarchy
                || tab._deckId != targetDeckId
            )
            {
                continue;
            }
            tab.Select();
            return $"OK selected Team Clash deck {targetDeckId}";
        }
        return "ERR Team Clash prebuilt deck tab is not ready";
    }

    private static string GrabClanBounty(string missionId)
    {
        var clan = FindClanManager();
        var provider = clan?._clanDataProvider;
        if (provider == null)
        {
            return "ERR ClanDataProvider not available";
        }
        provider.GrabBounty(missionId);
        return $"OK grabbing {missionId}";
    }

    private static string ClaimClanBounty(string missionId)
    {
        var clan = FindClanManager();
        var clanMissions = clan?.MissionDataProvider?.ClanMissionList;
        if (clanMissions == null)
        {
            return "ERR ClanMissionList not available";
        }
        for (var index = 0; index < clanMissions.Count; index++)
        {
            var mission = clanMissions[index]?.Mission.Value;
            if (mission?.Id != missionId)
            {
                continue;
            }
            if (!clanMissions[index].CanClaim.Value)
            {
                return $"ERR bounty {missionId} is not claimable";
            }
            clanMissions[index].ClaimReward();
            return $"OK claiming {missionId}";
        }
        return $"ERR bounty {missionId} not found";
    }

    private static List<(Deck Deck, ObservableDeck Observable)> OrderedDecks()
    {
        var manager = FindCollectionManager();
        var deckList = manager?.ObservableSortedDecks;
        if (deckList == null)
        {
            return new List<(Deck, ObservableDeck)>();
        }
        var entries = new List<(
            long Ticks,
            int SourceIndex,
            Deck Deck,
            ObservableDeck Observable
        )>();
        for (var index = 0; index < deckList.Count; index++)
        {
            var observable = deckList[index];
            if (observable == null)
            {
                continue;
            }
            var deck = observable.Deck.Value;
            if (deck == null)
            {
                continue;
            }
            var created = deck.TimeCreatedOrderBy.Ticks;
            if (created <= 0)
            {
                created = deck.TimeCreated.Ticks;
            }
            entries.Add((created, index, deck, observable));
        }
        return entries
            .OrderBy(entry => entry.Ticks)
            .ThenBy(entry => entry.SourceIndex)
            .Select(entry => (entry.Deck, entry.Observable))
            .ToList();
    }

    private static string ListDecks()
    {
        var ordered = OrderedDecks();
        if (ordered.Count == 0)
        {
            return "ERR deck list not available";
        }
        var result = new List<Dictionary<string, object?>>();
        for (var index = 0; index < ordered.Count; index++)
        {
            var deck = ordered[index].Deck;
            var observable = ordered[index].Observable;
            var cards = new List<string>();
            if (deck.Cards != null)
            {
                for (var cardIndex = 0; cardIndex < deck.Cards.Count; cardIndex++)
                {
                    var cardDefId = deck.Cards[cardIndex]?.CardDefId?.Key;
                    if (!string.IsNullOrWhiteSpace(cardDefId))
                    {
                        cards.Add(cardDefId);
                    }
                }
            }
            result.Add(
                new Dictionary<string, object?>
                {
                    ["slot"] = index + 1,
                    ["name"] = observable.Name.Value,
                    ["deck_id"] = deck.Id,
                    ["selected"] = observable.IsSelected.Value,
                    ["card_count"] = deck.Cards?.Count ?? 0,
                    ["cards"] = cards,
                }
            );
        }
        return "OK " + JsonSerializer.Serialize(result);
    }

    private static string SelectDeck(int slot)
    {
        var manager = FindCollectionManager();
        var ordered = OrderedDecks();
        if (manager == null || ordered.Count == 0)
        {
            return "ERR deck list not available";
        }
        var index = slot - 1;
        if (index < 0 || index >= ordered.Count)
        {
            return $"ERR deck slot {slot} is out of range";
        }
        var deck = ordered[index].Deck;
        if (deck == null || string.IsNullOrWhiteSpace(deck.Id))
        {
            return $"ERR deck slot {slot} is empty";
        }
        manager.SelectDeck(deck);
        FindPlayManager()?.SetDefaultDeckId(deck.Id);
        return $"OK selected deck slot {slot}: {deck.Name}";
    }

    private static string EscapeMissionValue(string value)
    {
        return value
            .Replace("|", " ")
            .Replace(";", " ")
            .Replace("~", " ")
            .Replace("\r", " ")
            .Replace("\n", " ");
    }

    private static bool HasActiveDescendant(
        Button button,
        string descendantName
    )
    {
        return HasActiveDescendant(button.transform, descendantName);
    }

    private static bool HasActiveDescendant(
        Transform root,
        string descendantName
    )
    {
        var transforms = root.GetComponentsInChildren<Transform>(true);
        for (var index = 0; index < transforms.Length; index++)
        {
            var transform = transforms[index];
            if (
                transform != null
                && transform.gameObject.activeInHierarchy
                && transform.name.Equals(
                    descendantName,
                    StringComparison.OrdinalIgnoreCase
                )
            )
            {
                return true;
            }
        }
        return false;
    }

    private static Transform? FindMilestoneRoot(Transform transform)
    {
        var current = transform;
        while (current != null)
        {
            if (
                current.name.IndexOf(
                    "Milestone ",
                    StringComparison.OrdinalIgnoreCase
                ) >= 0
            )
            {
                return current;
            }
            current = current.parent;
        }
        return null;
    }

    private static bool IsWeeklyMilestoneClaimable(Button button)
    {
        var root = FindMilestoneRoot(button.transform);
        var cell = root?.GetComponent<MilestoneCellView>();
        var provider = cell?.DataProvider;
        return provider != null && provider.IsRewardClaimable();
    }

    private static bool HasActiveAncestorDescendant(
        Transform transform,
        string ancestorName,
        string descendantName
    )
    {
        var current = transform;
        while (current != null)
        {
            if (
                current.name.IndexOf(
                    ancestorName,
                    StringComparison.OrdinalIgnoreCase
                ) >= 0
            )
            {
                return HasActiveDescendant(current, descendantName);
            }
            current = current.parent;
        }
        return false;
    }

    private static string DescribeConquestScrollers()
    {
        var controllers =
            Resources.FindObjectsOfTypeAll<ConquestMiniTowerListScrollerController>();
        var entries = new List<string>();
        for (var index = 0; index < controllers.Length; index++)
        {
            var controller = controllers[index];
            if (controller == null)
            {
                continue;
            }
            var scroller = controller._EnhancedScroller;
            entries.Add(
                $"{index}|active={controller.gameObject.activeInHierarchy}|"
                    + $"path={HierarchyPath(controller.transform)}|"
                    + $"assigned={(scroller != null)}|"
                    + $"cells={(scroller == null ? -2 : scroller.NumberOfCells)}|"
                    + $"position={(scroller == null ? -1 : scroller.ScrollPosition)}"
            );
        }
        return "OK " + string.Join(";", entries);
    }

    private static string SelectConquestTier(int tierIndex)
    {
        var controllers =
            Resources.FindObjectsOfTypeAll<ConquestMiniTowerListScrollerController>();
        if (controllers.Length == 0)
        {
            return "ERR ConquestMiniTowerListScrollerController not found";
        }

        EnhancedScroller? scroller = null;
        for (var index = 0; index < controllers.Length; index++)
        {
            var candidate = controllers[index];
            if (candidate == null
                || !candidate.gameObject.activeInHierarchy
                || candidate._EnhancedScroller == null
                || candidate._EnhancedScroller.NumberOfCells <= 0)
            {
                continue;
            }
            scroller = candidate._EnhancedScroller;
            break;
        }
        if (scroller == null)
        {
            return "ERR active conquest EnhancedScroller not ready";
        }
        if (tierIndex < 0 || tierIndex >= scroller.NumberOfCells)
        {
            return $"ERR tierIndex out of range 0..{scroller.NumberOfCells - 1}";
        }

        scroller.JumpToDataIndex(tierIndex);
        return $"OK selected conquest tier {tierIndex} of {scroller.NumberOfCells}";
    }

    private static string HierarchyPath(Transform transform)
    {
        var parts = new List<string>();
        var current = transform;
        while (current != null)
        {
            parts.Add(current.name);
            current = current.parent;
        }
        parts.Reverse();
        return string.Join("/", parts);
    }

    private static string Stage(
        GameViewController? controller,
        int cardEntityId,
        int locationEntityId
    )
    {
        if (controller == null)
        {
            return "ERR controller not active";
        }

        var cardView = controller.GetCardView(cardEntityId);
        var zoneView = controller.GetZoneView(locationEntityId);
        if (zoneView == null)
        {
            zoneView = controller.GetLocationView(locationEntityId);
        }
        if (cardView == null)
        {
            return $"ERR CardView not found for {cardEntityId}";
        }
        if (zoneView == null)
        {
            return $"ERR ZoneView not found for {locationEntityId}";
        }

        if (!controller.StageCard(cardView, zoneView))
        {
            return "ERR StageCard rejected";
        }
        return $"OK staged {cardEntityId} at location {locationEntityId}";
    }

    private static string Activate(
        GameViewController? controller,
        int cardEntityId
    )
    {
        if (controller == null)
        {
            return "ERR controller not active";
        }
        return controller.ActivateCard(cardEntityId)
            ? $"OK activated {cardEntityId}"
            : "ERR ActivateCard rejected";
    }

    private static string Zoom(
        GameViewController? controller,
        int cardEntityId
    )
    {
        if (controller == null)
        {
            return "ERR controller not active";
        }
        var cardView = controller.GetCardView(cardEntityId);
        if (cardView == null)
        {
            return $"ERR CardView not found for {cardEntityId}";
        }
        var inputManager = UnityEngine.Object.FindFirstObjectByType<GameInputManager>(
            FindObjectsInactive.Include
        );
        if (inputManager == null)
        {
            return "ERR GameInputManager not active";
        }
        if (!inputManager.CanZoomCard(cardView))
        {
            return "ERR card cannot be zoomed";
        }
        return inputManager.ZoomCard(cardView)
            ? $"OK zoomed {cardEntityId}"
            : "ERR ZoomCard rejected";
    }

    private static string UnZoom(
        GameViewController? controller,
        int cardEntityId
    )
    {
        if (controller == null)
        {
            return "ERR controller not active";
        }
        var cardView = controller.GetCardView(cardEntityId);
        if (cardView == null)
        {
            return $"ERR CardView not found for {cardEntityId}";
        }
        var inputManager = UnityEngine.Object.FindFirstObjectByType<GameInputManager>(
            FindObjectsInactive.Include
        );
        if (inputManager == null)
        {
            return "ERR GameInputManager not active";
        }
        inputManager.UnZoomCard(cardView);
        return $"OK unzoomed {cardEntityId}";
    }
}
