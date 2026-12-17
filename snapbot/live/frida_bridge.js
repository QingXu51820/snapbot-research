const gameAssembly = Process.getModuleByName("GameAssembly.dll");

function gameExport(name) {
  return gameAssembly.getExportByName(name);
}

const il2cpp = {
  domain_get: new NativeFunction(gameExport("il2cpp_domain_get"), "pointer", []),
  thread_attach: new NativeFunction(gameExport("il2cpp_thread_attach"), "pointer", ["pointer"]),
  domain_get_assemblies: new NativeFunction(
    gameExport("il2cpp_domain_get_assemblies"),
    "pointer",
    ["pointer", "pointer"],
  ),
  assembly_get_image: new NativeFunction(
    gameExport("il2cpp_assembly_get_image"),
    "pointer",
    ["pointer"],
  ),
  image_get_name: new NativeFunction(
    gameExport("il2cpp_image_get_name"),
    "pointer",
    ["pointer"],
  ),
  class_from_name: new NativeFunction(
    gameExport("il2cpp_class_from_name"),
    "pointer",
    ["pointer", "pointer", "pointer"],
  ),
  class_get_type: new NativeFunction(
    gameExport("il2cpp_class_get_type"),
    "pointer",
    ["pointer"],
  ),
  type_get_name: new NativeFunction(
    gameExport("il2cpp_type_get_name"),
    "pointer",
    ["pointer"],
  ),
  class_get_method_from_name: new NativeFunction(
    gameExport("il2cpp_class_get_method_from_name"),
    "pointer",
    ["pointer", "pointer", "int"],
  ),
  runtime_invoke: new NativeFunction(
    gameExport("il2cpp_runtime_invoke"),
    "pointer",
    ["pointer", "pointer", "pointer", "pointer"],
  ),
  object_get_class: new NativeFunction(
    gameExport("il2cpp_object_get_class"),
    "pointer",
    ["pointer"],
  ),
};

const domain = il2cpp.domain_get();
il2cpp.thread_attach(domain);

const images = [];
{
  const count = Memory.alloc(Process.pointerSize);
  const assemblies = il2cpp.domain_get_assemblies(domain, count);
  const total = count.readULong();
  for (let i = 0; i < total; i++) {
    const assembly = assemblies.add(i * Process.pointerSize).readPointer();
    if (!assembly.isNull()) {
      images.push(il2cpp.assembly_get_image(assembly));
    }
  }
}

const klassCache = new Map();

function readCString(pointer) {
  return pointer.isNull() ? null : pointer.readUtf8String();
}

function findClass(namespace, name) {
  const key = `${namespace}.${name}`;
  if (klassCache.has(key)) {
    return klassCache.get(key);
  }
  const namespaceBuffer = Memory.allocUtf8String(namespace);
  const nameBuffer = Memory.allocUtf8String(name);
  for (const image of images) {
    const klass = il2cpp.class_from_name(image, namespaceBuffer, nameBuffer);
    if (!klass.isNull()) {
      klassCache.set(key, klass);
      return klass;
    }
  }
  klassCache.set(key, NULL);
  return NULL;
}

function findMethod(klass, name, argc) {
  const method = il2cpp.class_get_method_from_name(
    klass,
    Memory.allocUtf8String(name),
    argc,
  );
  if (method.isNull()) {
    throw new Error(`method not found: ${name}/${argc}`);
  }
  return method;
}

function invoke(method, object, args) {
  const exception = Memory.alloc(Process.pointerSize);
  exception.writePointer(NULL);
  let params = NULL;
  if (args && args.length) {
    params = Memory.alloc(Process.pointerSize * args.length);
    for (let i = 0; i < args.length; i++) {
      params.add(i * Process.pointerSize).writePointer(args[i]);
    }
  }
  const result = il2cpp.runtime_invoke(method, object, params, exception);
  const thrown = exception.readPointer();
  if (!thrown.isNull()) {
    throw new Error(`IL2CPP exception at ${thrown}`);
  }
  return result;
}

const unityObjectClass = findClass("UnityEngine", "Object");
const resourcesClass = findClass("UnityEngine", "Resources");
const providerClass = findClass("CubeUnity.App.Game", "GameViewControllerProvider");
const inputManagerClass = findClass("CubeUnity.App.Game", "GameInputManager");
const gameViewControllerClass = findClass("CubeUnity.App.Game", "GameViewController");
const locationControllerClass = findClass("CubeUnity.App.Game", "LocationController");
const locationClass = findClass("CubeGame", "Location");
const entityClass = findClass("CubeGame", "Entity");

if (unityObjectClass.isNull()) throw new Error("UnityEngine.Object not found");
if (resourcesClass.isNull()) throw new Error("UnityEngine.Resources not found");
if (providerClass.isNull()) throw new Error("GameViewControllerProvider not found");
if (inputManagerClass.isNull()) throw new Error("GameInputManager not found");
if (gameViewControllerClass.isNull()) throw new Error("GameViewController not found");
if (locationControllerClass.isNull()) throw new Error("LocationController not found");
if (locationClass.isNull()) throw new Error("Location not found");
if (entityClass.isNull()) throw new Error("Entity not found");

const findFirstObjectMethod = findMethod(
  unityObjectClass,
  "FindFirstObjectByType",
  1,
);
const findObjectsOfTypeAllMethod = findMethod(
  resourcesClass,
  "FindObjectsOfTypeAll",
  1,
);
const providerGetterMethod = findMethod(
  providerClass,
  "get_GameViewController",
  0,
);
const getLocationControllersMethod = findMethod(
  gameViewControllerClass,
  "GetLocationControllers",
  0,
);
const getLocationModelMethod = findMethod(
  locationControllerClass,
  "get_LocationModel",
  0,
);
const getEntityIdMethod = findMethod(entityClass, "get_EntityId", 0);
const getLocationSlotIndexMethod = findMethod(locationClass, "get_SlotIndex", 0);
const getZoneViewMethod = findMethod(gameViewControllerClass, "GetZoneView", 1);
const stageCardMethod = findMethod(gameViewControllerClass, "StageCard", 2);
const dropCardMethod = findMethod(inputManagerClass, "DropCard", 2);
const startDragCardMethod = findMethod(inputManagerClass, "StartDragCard", 1);

const findFirstObject = new NativeFunction(
  gameAssembly.base.add(0x48DEB30),
  "pointer",
  ["pointer", "pointer"],
);
const findObjectsOfTypeAll = new NativeFunction(
  gameAssembly.base.add(0x48DEF40),
  "pointer",
  ["pointer", "pointer"],
);
const getProviderGameViewController = new NativeFunction(
  gameAssembly.base.add(0x4C1570),
  "pointer",
  ["pointer", "pointer"],
);
const getLocationControllers = new NativeFunction(
  gameAssembly.base.add(0x5DA300),
  "pointer",
  ["pointer", "pointer"],
);
const getLocationModel = new NativeFunction(
  gameAssembly.base.add(0x5E0CE0),
  "pointer",
  ["pointer", "pointer"],
);
const getEntityId = new NativeFunction(
  gameAssembly.base.add(0x4B7500),
  "int",
  ["pointer", "pointer"],
);
const getLocationSlotIndex = new NativeFunction(
  gameAssembly.base.add(0x292A190),
  "int",
  ["pointer", "pointer"],
);
const getZoneView = new NativeFunction(
  gameAssembly.base.add(0x5DA3F0),
  "pointer",
  ["pointer", "int", "pointer"],
);

function findAll(klass) {
  debugStage = "findAll type";
  const type = il2cpp.class_get_type(klass);
  debugStage = "findAll invoke";
  const result = findObjectsOfTypeAll(
    type,
    NULL,
  );
  if (result.isNull()) {
    debugStage = "findAll null";
    return [];
  }
  debugStage = "findAll array";
  const length = result.add(0x18).readInt();
  const items = result.add(0x20);
  const found = [];
  for (let i = 0; i < length; i++) {
    const item = items.add(i * Process.pointerSize).readPointer();
    if (!item.isNull()) {
      found.push(item);
    }
  }
  return found;
}

function findFirst(klass) {
  const matches = findAll(klass);
  return matches.length ? matches[0] : NULL;
}

function currentObjects() {
  il2cpp.thread_attach(domain);
  debugStage = "find provider";
  const provider = findFirst(providerClass);
  let gameViewController = NULL;
  if (!provider.isNull()) {
    debugStage = "get game view controller";
    gameViewController = getProviderGameViewController(
      provider,
      providerGetterMethod,
    );
  }
  debugStage = "find input manager";
  const inputManager = findFirst(inputManagerClass);
  return { provider, gameViewController, inputManager };
}

const queue = [];
let debugStage = "idle";

function processQueue() {
  while (queue.length > 0) {
    const request = queue.shift();
    try {
      debugStage = "currentObjects";
      const objects = currentObjects();
      if (request.command === "inspect") {
        debugStage = "inspect";
        send({
          type: "result",
          id: request.id,
          result: {
            provider: objects.provider.toString(),
            gameViewController: objects.gameViewController.toString(),
            inputManager: objects.inputManager.toString(),
          },
        });
      } else if (request.command === "locations") {
        if (objects.gameViewController.isNull()) {
          throw new Error("GameViewController is not active");
        }
        const controllers = getLocationControllers(
          objects.gameViewController,
          getLocationControllersMethod,
        );
        if (controllers.isNull()) {
          throw new Error("GetLocationControllers returned null");
        }
        const items = controllers.add(0x10).readPointer();
        const size = controllers.add(0x18).readInt();
        const locations = [];
        for (let i = 0; i < size; i++) {
          const controller = items.add(i * Process.pointerSize).readPointer();
          if (controller.isNull()) continue;
          const model = getLocationModel(controller, getLocationModelMethod);
          if (model.isNull()) continue;
          const entityId = getEntityId(model, getEntityIdMethod);
          const slotIndex = getLocationSlotIndex(
            model,
            getLocationSlotIndexMethod,
          );
          const view = getZoneView(
            objects.gameViewController,
            entityId,
            getZoneViewMethod,
          );
          locations.push({
            entity_id: entityId,
            slot_index: slotIndex,
            zone_view: view.toString(),
          });
        }
        send({
          type: "result",
          id: request.id,
          result: { locations },
        });
      } else {
        throw new Error(`unknown command: ${request.command}`);
      }
    } catch (error) {
      send({
        type: "result",
        id: request.id,
        error: `${debugStage}: ${String(error)}`,
      });
    }
  }
}

function installQueueHook(rva) {
  Interceptor.attach(gameAssembly.base.add(rva), {
    onEnter() {
      processQueue();
    },
  });
}

// GameInputManager.Update and DragInputManager.Tick cover match and menu scenes.
installQueueHook(0x6aFF80);
installQueueHook(0xb901c0);

let nextRequestId = 1;
rpc.exports = {
  inspect() {
    const id = nextRequestId++;
    queue.push({ id, command: "inspect" });
    return id;
  },
  locations() {
    const id = nextRequestId++;
    queue.push({ id, command: "locations" });
    return id;
  },
  rawInspect() {
    debugStage = "rawInspect";
    const objects = currentObjects();
    return {
      provider: objects.provider.toString(),
      gameViewController: objects.gameViewController.toString(),
      inputManager: objects.inputManager.toString(),
    };
  },
  constants() {
    const providerType = il2cpp.class_get_type(providerClass);
    return {
      resources_class: resourcesClass.toString(),
      provider_class: providerClass.toString(),
      input_class: inputManagerClass.toString(),
      find_all_method: findObjectsOfTypeAllMethod.toString(),
      find_all_address: gameAssembly.base.add(0x48DEB30).toString(),
      provider_type: providerType.toString(),
      provider_type_name: readCString(il2cpp.type_get_name(providerType)),
    };
  },
};

send({ type: "ready", base: gameAssembly.base.toString() });
