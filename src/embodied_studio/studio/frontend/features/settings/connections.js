import { api } from "../../core/api.js";
import { $, choice, node, notice } from "../../core/dom.js";
import { ui } from "../../core/i18n.js";
import { connectionState, uiState, workspaceState } from "../../core/state.js";
import { openEnvironment } from "./environment.js";
import { changeAccount, clearModelSelection, loadSceneModels, profileChanged } from "./models.js";

const connectionLists = {scene: [], vlm: []};
const connectionPresets = {scene: [], vlm: []};
const connectionImports = {scene: [], vlm: []};

const connectionRequests = {scene: 0, vlm: 0};

const connectionStates = {scene: new Map(), vlm: new Map()};

function connectionSelection(role) {
  const selected = connectionLists[role].find(c => c.id === $(role + '-connection').value);
  return selected ? {connection: selected.id, provider: selected.provider} : {};
}

function connectionTarget(role) {
  if (role === 'scene') return {};
  const selected = workspaceState.options.profiles.find(p=>p.id===$('profile').value);
  const profile = selected ? selected.id : workspaceState.options.profiles[0]?.id;
  const endpoint = selected ? $('service-endpoint').value.trim() : '';
  return {profile, ...(endpoint ? {endpoint} : {})};
}

function accountAction(role, operation, payload) {
  return api('connections', {operation, payload, ...connectionTarget(role)});
}

async function ensureModelConnection(role) {
  const selected=connectionLists[role].find(c=>c.id===$(role+'-connection').value);
  if(!selected || selected.enabled===false) {
    clearModelSelection(role,ui('Open Accounts to connect, then choose a model.'));
    return false;
  }
  if(selected.provider==='chatgpt') {
    const status=await accountAction(role,'status',{id:selected.id});
    if(status.state!=='connected') {
      clearModelSelection(role,ui('Sign in through Accounts to load your models.'));
      return false;
    }
  }
  return true;
}

async function refreshConnectionChoices(role) {
  const request = ++connectionRequests[role];
  const target = connectionTarget(role), select = $(role + '-connection');
  const key = 'studio-connection-' + role + '-' + (target.endpoint || target.profile || 'author');
  const previous = (select.dataset.storageKey === key ? select.value : null) || localStorage.getItem(key);
  const response = await api('connections?' + new URLSearchParams(target));
  if (request !== connectionRequests[role]) return;
  connectionLists[role] = response.connections;
  connectionPresets[role] = response.presets || [];
  connectionImports[role] = response.imports || [];
  select.replaceChildren();
  response.connections.forEach(c => choice(select, c.id, c.label + (c.enabled === false ? ui(' · Not connected') : '')));
  // The choice made in this browser, else the connection the deployment configured, else the first usable one.
  const configured = role === 'scene' ? workspaceState.options.authoring?.connection
    : workspaceState.options.profiles.find(p => p.id === target.profile)?.connection;
  const listed = id => response.connections.some(c => c.id === id);
  select.value = listed(previous) ? previous : listed(configured) ? configured
    : (response.connections.find(c=>c.enabled!==false)?.id || response.connections[0]?.id || '');
  select.dataset.storageKey = key;
}

function setupConnections() {
    for (const role of ['scene','vlm']) {
      $(role+'-connection').onchange = async () => {
        localStorage.setItem($(role+'-connection').dataset.storageKey, $(role+'-connection').value);
        clearModelSelection(role);
        try {await (role==='scene'?loadSceneModels():profileChanged(false));} catch(error){notice(error);}
      };
      $('refresh-'+role+'-models').onclick = async () => {
        const id=$(role+'-connection').value;
        clearModelSelection(role,ui('Refreshing model catalogue…'),'reading');
        try {await accountAction(role,'refresh_models',{id});await(role==='scene'?loadSceneModels():profileChanged(false));}
        catch(error){clearModelSelection(role,error.message,'unavailable');}
      };
    }
    $('open-connections').onclick = () => openAccounts(uiState.workflowStage==='evaluate'?'vlm':'scene');
    document.querySelectorAll('[data-manage-models]').forEach(button=>button.onclick=()=>openAccounts(button.dataset.manageModels));
    $('close-connections').onclick = () => $('connections-dialog').close();
    $('connections-dialog').addEventListener('close',()=>{clearInterval(connectionState.connectionPoll);connectionState.connectionPoll=null;connectionState.connectionDialogGeneration++;});
}

function openAccounts(role='scene') {
  $('connections-dialog').showModal();
  showConnections(role).catch(notice);
}

function connectionStatusText(state) {
  return ({connected:ui('Signed in'),signed_out:ui('Signed out'),disabled:ui('connection|Disabled'),server_credentials:ui('Server credentials'),pending:ui('Sign-in pending'),failed:ui('Sign-in failed'),expired:ui('Sign-in expired'),cancelled:ui('Cancelled')})[state] || ui('Unavailable');
}

function providerLabel(provider) {
  return workspaceState.options.providers.find(item => item.id === provider)?.label || provider || ui('Configured connection');
}

// Families whose client can use a compatible endpoint; it must speak that client's own API.
function compatibleFamilies() {
  return workspaceState.options.model_families.filter(family => family.compatible_endpoint);
}

function connectionKind(c) {
  const family = compatibleFamilies().find(item => item.id === c.model_family);
  return providerLabel(c.provider) + (family ? ' · ' + family.name + ' · ' + family.client : '');
}

function connectionSource(c) {
  if (!c.discovered) return null;
  if (c.provider === 'amazon-bedrock') return ui('Found on this host · AWS credentials · ') + (c.region || '');
  return ui('Found on this host · ') + (c.env_key || '');
}

async function showConnections(role=connectionState.connectionDialogRole) {
  clearInterval(connectionState.connectionPoll);connectionState.connectionPoll=null;
  const generation=++connectionState.connectionDialogGeneration;
  connectionState.connectionDialogRole=role;
  const container=$('connections-content');container.replaceChildren();
  $('connections-title').textContent=ui('Accounts');
  container.append(node('p',ui('Sign in, then select accounts independently in Build and Evaluate.'),'account-intro'));
  const context=node('div',undefined,'account-context');
  context.append(node('span',role==='scene'?ui('Accounts available to the Authoring Agent'):ui('Accounts available to this evaluation service')));
  const runtime=node('button',ui('Environment'),'text-button');runtime.type='button';
  runtime.onclick=()=>{$('connections-dialog').close();openEnvironment(role==='scene'?0:1);};context.append(runtime);container.append(context);
  const list=node('div',undefined,'account-list');list.append(node('p',ui('Reading account status…'),'muted small'));container.append(list);
  try {
    await refreshConnectionChoices(role);
    if(generation!==connectionState.connectionDialogGeneration)return;
    const records=await Promise.all(connectionLists[role].map(async c=>{
      try {return {...c,...await accountAction(role,'status',{id:c.id})};}
      catch(error){return {...c,state:'unavailable',error:error.message};}
    }));
    if(generation!==connectionState.connectionDialogGeneration)return;
    list.replaceChildren();
    for(const c of records) {
      connectionStates[role].set(c.id,c);
      const row=node('section',undefined,'account-row'), avatar=node('div',providerLabel(c.provider).charAt(0),'account-avatar');
      const body=node('div',undefined,'account-body'), top=node('div',undefined,'account-heading');
      top.append(node('h3',c.label),node('span',connectionStatusText(c.provider==='chatgpt'&&c.state==='disabled'?'signed_out':c.state),'account-state'));
      body.append(top,node('p',connectionKind(c),'account-provider'));
      if(connectionSource(c))body.append(node('p',connectionSource(c),'account-source'));
      if(c.email)body.append(node('p',c.email,'account-email'));
      if(c.error)body.append(node('p',c.error,'account-error'));
      const action=node('button',c.provider==='chatgpt'?(c.state==='connected'?ui('Sign out'):ui('Sign in')):(c.state==='disabled'?ui('Connect'):ui('Disconnect')),'account-action');
      action.type='button';
      action.onclick=async()=>{
        action.disabled=true;
        try {
          if(c.provider==='chatgpt'&&c.state!=='connected') return await beginAccountLogin(role,c);
          await changeAccount(async()=>{
            await accountAction(role,c.provider==='chatgpt'?'logout':(c.state==='disabled'?'enable':'disable'),{id:c.id});
            await showConnections(role);
          });
        }catch(error){notice(error);action.disabled=false;}
      };
      const rename = node('button', ui('Rename'), 'account-action');
      rename.type = 'button';
      rename.onclick = () => editConnectionName(role, c, row, rename);
      const actions = node('div', undefined, 'account-row-actions');
      actions.append(rename, action);
      row.append(avatar,body,actions);list.append(row);
    }
    // New accounts first, side by side; importing an existing sign-in takes its own full-width row.
    const footer=node('div',undefined,'account-footer'),add=node('button',ui('＋ Add ChatGPT account'));
    add.type='button';add.onclick=()=>showAccountCreate(role);footer.append(add);
    if (connectionPresets[role].length) {
      const apiConnection = node('button', ui('＋ Add API connection'));
      apiConnection.type = 'button';
      apiConnection.onclick = () => showApiConnectionCreate(role);
      footer.append(apiConnection);
    }
    for (const found of connectionImports[role]) {
      const importing = node('button', ui('Import sign-in from this computer'), 'account-import');
      importing.type = 'button';
      importing.onclick = () => showLoginImport(role, found);
      footer.append(importing);
    }
    container.append(footer);
  }catch(error){list.replaceChildren(node('p',error.message,'account-error'));}
}

function editConnectionName(role, connection, row, trigger) {
  const original = Array.from(row.children);
  const form = node('form', undefined, 'account-rename');
  const label = node('label', ui('Connection name'));
  const input = node('input');
  input.value = connection.label;
  input.required = true;
  label.append(input);
  const actions = node('div', undefined, 'dialog-actions');
  const cancel = node('button', ui('Cancel'));
  cancel.type = 'button';
  cancel.onclick = () => {row.replaceChildren(...original); trigger.focus();};
  const save = node('button', ui('Save name'), 'primary');
  save.type = 'submit';
  const error = node('p', undefined, 'account-error');
  error.setAttribute('role', 'status');
  actions.append(cancel, save);
  form.append(label, actions, error);
  row.replaceChildren(form);
  input.focus();
  input.select();
  form.onsubmit = async event => {
    event.preventDefault();
    const name = input.value.trim();
    if (!name) {input.focus(); error.textContent = ui('Enter a connection name.'); return;}
    save.disabled = cancel.disabled = true;
    try {
      await accountAction(role, 'rename', {id: connection.id, label: name});
      // Each selector reads its own service. Equal IDs may belong to different hosts.
      const other = role === 'scene' ? 'vlm' : 'scene';
      refreshConnectionChoices(other).catch(() => {});
      if (form.isConnected && $('connections-dialog').open) {
        await showConnections(role);
      } else {
        await refreshConnectionChoices(role);
      }
    } catch (failure) {
      error.textContent = failure.message;
    } finally {
      save.disabled = cancel.disabled = false;
    }
  };
}

function showApiConnectionCreate(role) {
  const container = $('connections-content');
  const form = node('form', undefined, 'account-create');
  const kind = node('select'), vendor = node('select'), client = node('select');
  kind.id = 'connection-kind';
  vendor.id = 'connection-preset';
  client.id = 'connection-client';
  for (const family of compatibleFamilies()) choice(client, family.id, family.name + ' · ' + family.client);
  choice(kind, 'official', ui('Official API'));
  choice(kind, 'compatible', ui('Compatible endpoint (advanced)'));
  choice(kind, 'bedrock', ui('Named Bedrock profile (advanced)'));
  const presets = connectionPresets[role];
  for (const preset of presets) choice(vendor, preset.id, preset.label);
  const input = (id, options = {}) => Object.assign(node('input'), {id, ...options});
  const name = input('api-connection-name', {required: true});
  const endpoint = input('api-connection-endpoint');
  const credential = input('api-connection-credential', {autocomplete: 'off'});
  const limit = input('api-connection-image-limit', {type: 'number', min: 1, step: 1});
  const profile = input('api-connection-aws-profile', {autocomplete: 'off'});
  const region = input('api-connection-region', {autocomplete: 'off'});
  const secret = input('api-connection-key', {type: 'password', autocomplete: 'new-password'});
  const field = (text, control) => {
    const label = node('label', text);
    label.append(control);
    return label;
  };
  const local = !connectionTarget(role).profile &&
    ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname);
  const rows = {
    vendor: field(ui('Provider'), vendor), name: field(ui('Connection name'), name),
    client: field(ui('Client that uses this endpoint'), client),
    endpoint: field(ui('Endpoint'), endpoint),
    credential: field(ui('Credential environment variable'), credential),
    limit: field(ui('Image limit per request (optional; only when lower than the model family limit)'), limit),
    profile: field(ui('AWS profile'), profile), region: field(ui('AWS region'), region),
    secret: field(ui('API key for the local credential store (optional)'), secret),
  };
  const note = node('p', undefined, 'muted small');
  const render = () => {
    const mode = kind.value, preset = presets.find(item => item.id === vendor.value);
    const shown = {official: ['vendor', 'name', 'endpoint', 'credential', ...(local ? ['secret'] : [])],
                   compatible: ['name', 'client', 'endpoint', 'credential', 'limit'],
                   bedrock: ['name', 'profile', 'region', 'endpoint', 'credential', 'limit']}[mode];
    for (const [key, row] of Object.entries(rows)) row.hidden = !shown.includes(key);
    endpoint.readOnly = mode === 'official';
    endpoint.required = credential.required = mode === 'compatible';
    profile.required = region.required = mode === 'bedrock';
    if (mode === 'official' && preset) {
      endpoint.value = preset.base_url || '';
      credential.value = preset.env_key || '';
    } else if (endpoint.readOnly === false && presets.some(item => item.base_url === endpoint.value)) {
      endpoint.value = '';
      credential.value = '';
    }
    note.textContent = {
      official: ui('The inference host reads the key from this variable. The connection stores only its name.'),
      compatible: ui('An HTTPS endpoint that serves the chosen client\'s own API (see Compatible Endpoints in the installation guide). Every model it lists runs with that client. The key stays in the named variable on the inference host.'),
      bedrock: ui('Uses this AWS profile on the inference host. Kimi and Grok also need the Bedrock OpenAI-compatible endpoint and a Bedrock API key variable.'),
    }[mode];
  };
  const error = node('p', undefined, 'account-error');
  error.setAttribute('role', 'status');
  const actions = node('div', undefined, 'dialog-actions');
  const back = node('button', ui('Back'));
  const save = node('button', ui('Save API connection'), 'primary');
  back.type = 'button';
  back.onclick = () => { secret.value = ''; showConnections(role).catch(notice); };
  save.type = 'submit';
  actions.append(back, save);
  form.append(field(ui('Connection type'), kind), ...Object.values(rows), note, error, actions);
  container.replaceChildren(form);
  render();
  kind.onchange = vendor.onchange = render;
  form.onsubmit = async event => {
    event.preventDefault();
    const mode = kind.value, suffix = crypto.randomUUID().slice(0, 8);
    const compatible = endpoint.value.trim() ? {
      base_url: endpoint.value.trim(), env_key: credential.value.trim(),
      ...(limit.value ? {native_image_limit: Number(limit.value)} : {}),
    } : {};
    const payload = {
      official: {id: vendor.value + '-' + suffix, label: name.value.trim(), preset: vendor.value,
                 env_key: credential.value.trim()},
      compatible: {id: 'compatible-' + suffix, label: name.value.trim(), provider: 'openai-compatible',
                   model_family: client.value, ...compatible},
      bedrock: {id: 'bedrock-' + suffix, label: name.value.trim(), provider: 'amazon-bedrock',
                aws_profile: profile.value.trim(), region: region.value.trim(), ...compatible},
    }[mode];
    if (mode === 'official' && local && secret.value) payload.api_key = secret.value;
    secret.value = '';
    save.disabled = true;
    error.textContent = '';
    try {
      const connection = await accountAction(role, 'create', payload);
      await changeAccount(async () => {
        await refreshConnectionChoices(role);
        const selected = $(role + '-connection');
        selected.value = connection.id;
        localStorage.setItem(selected.dataset.storageKey, connection.id);
        await showConnections(role);
      });
    } catch (failure) {
      error.textContent = failure.message;
    } finally {
      delete payload.api_key;
      save.disabled = false;
    }
  };
}

function showLoginImport(role, found) {
  const container = $('connections-content');
  const pane = node('form', undefined, 'account-create');
  const label = node('label', ui('Account name')), name = node('input');
  name.required = true;
  name.value = ui('ChatGPT (imported)');
  label.append(name);
  pane.append(node('h3', found.label),
    node('p', ui('Copy the existing sign-in from ') + found.location +
      ui(' into a new account connection? Its tokens are copied into this connection\'s private folder and never shown.'), 'muted small'),
    label);
  const error = node('p', undefined, 'account-error');
  error.setAttribute('role', 'status');
  const actions = node('div', undefined, 'dialog-actions');
  const back = node('button', ui('Cancel')), confirm = node('button', ui('Import sign-in'), 'primary');
  back.type = 'button';
  back.onclick = () => showConnections(role).catch(notice);
  confirm.type = 'submit';
  actions.append(back, confirm);
  pane.append(error, actions);
  container.replaceChildren(pane);
  pane.onsubmit = async event => {
    event.preventDefault();
    confirm.disabled = true;
    try {
      const id = 'chatgpt-' + crypto.randomUUID().slice(0, 8);
      const connection = await accountAction(role, 'import_login', {id, label: name.value.trim(), confirmed: true});
      await changeAccount(async () => {
        await refreshConnectionChoices(role);
        const selected = $(role + '-connection');
        selected.value = connection.id;
        localStorage.setItem(selected.dataset.storageKey, connection.id);
        await showConnections(role);
      });
    } catch (failure) {
      error.textContent = failure.message;
      confirm.disabled = false;
    }
  };
}

function showAccountCreate(role) {
  const container=$('connections-content');container.replaceChildren();
  const form=node('form',undefined,'account-create'), label=node('label',ui('Account name')), name=node('input');
  name.required=true;name.value=ui('Personal account');label.append(name);
  const buttons=node('div',undefined,'dialog-actions'),back=node('button',ui('Back')),create=node('button',ui('Continue to sign in'),'primary');back.type='button';back.onclick=()=>showConnections(role).catch(notice);create.type='submit';buttons.append(back,create);form.append(label,buttons);container.append(form);
  form.onsubmit=async event=>{
    event.preventDefault();create.disabled=true;
    try {
      const id='chatgpt-'+crypto.randomUUID().slice(0,8);
      const c=await accountAction(role,'create',{id,label:name.value,provider:'chatgpt'});
      await refreshConnectionChoices(role);await beginAccountLogin(role,c);
    }catch(error){notice(error);create.disabled=false;}
  };
}

async function beginAccountLogin(role,c) {
  clearInterval(connectionState.connectionPoll);connectionState.connectionPoll=null;
  const generation=++connectionState.connectionDialogGeneration,container=$('connections-content');container.replaceChildren();
  container.append(node('p',ui('Preparing official sign-in…'),'account-intro'));
  try {
    const result=await accountAction(role,'login',{id:c.id,method:'device'});
    if(generation!==connectionState.connectionDialogGeneration)return;
    container.replaceChildren();
    const pane=node('div',undefined,'account-login');pane.append(node('h3',c.label),node('p',ui('Open the official page, then enter this device code.'),'muted small'));
    const code=node('div',result.userCode||'', 'login-code'),copy=node('button',ui('Copy code'));
    copy.type='button';copy.onclick=async()=>{try{await navigator.clipboard.writeText((result.userCode||'').replace(/-/g,''));copy.textContent=ui('Copied');}catch{copy.textContent=ui('Select the code above');}};
    const link=node('a',ui('Open official sign-in page ↗'),'account-signin-link');
    const url=new URL(result.verificationUrl);if(url.protocol!=='https:')throw Error(ui('Expected an HTTPS authorization page'));
    link.href=url.href;link.target='_blank';link.rel='noopener noreferrer';
    const status=node('p',ui('Waiting for you to complete sign-in…'),'account-login-status');
    const cancel=node('button',ui('Cancel sign-in'));cancel.type='button';cancel.onclick=async()=>{clearInterval(connectionState.connectionPoll);await accountAction(role,'cancel',{id:c.id});await showConnections(role);};
    pane.append(code,copy,link,status,cancel);container.append(pane);
    let polling=false;
    connectionState.connectionPoll=setInterval(async()=>{
      if(polling)return;polling=true;
      try {
        const current=await accountAction(role,'status',{id:c.id});
        if(generation!==connectionState.connectionDialogGeneration)return;
        if(['connected','failed','expired','cancelled'].includes(current.state)) {
          clearInterval(connectionState.connectionPoll);connectionState.connectionPoll=null;
          if(current.state==='connected') {
            await changeAccount(async()=>{
              $(role+'-connection').value=c.id;localStorage.setItem($(role+'-connection').dataset.storageKey,c.id);
              await showConnections(role);
            });
          }else {status.textContent=connectionStatusText(current.state);}
        }
      }catch(error){status.textContent=error.message;}finally{polling=false;}
    },2000);
  }catch(error){container.replaceChildren(node('p',error.message,'account-error'));const back=node('button',ui('Back'));back.onclick=()=>showConnections(role).catch(notice);container.append(back);}
}

export { connectionSelection, ensureModelConnection, openAccounts, refreshConnectionChoices, setupConnections, showConnections };
