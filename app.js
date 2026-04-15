// State management
const state = {
    threadId: generateUUID(),
    messages: [],
    kb: null,
    pdfMeta: null,
    reportCache: {},
    selectedFile: null
};

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    document.getElementById('threadId').textContent = state.threadId;
    setupEventListeners();
});

function generateUUID() {
    return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, function(c) {
        const r = Math.random() * 16 | 0;
        const v = c === 'x' ? r : (r & 0x3 | 0x8);
        return v.toString(16);
    });
}

function setupEventListeners() {
    // File upload
    const uploadArea = document.getElementById('uploadArea');
    const fileInput = document.getElementById('fileInput');
    
    uploadArea.addEventListener('click', () => fileInput.click());
    
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('dragover');
    });
    
    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('dragover');
    });
    
    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('dragover');
        const files = e.dataTransfer.files;
        if (files.length > 0 && files[0].type === 'application/pdf') {
            fileInput.files = files;
            handleFileSelect(files[0]);
        }
    });
    
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFileSelect(e.target.files[0]);
        }
    });
    
    // Build KB button
    document.getElementById('buildKbBtn').addEventListener('click', buildKnowledgeBase);
    
    // Chat
    document.getElementById('sendBtn').addEventListener('click', sendMessage);
    document.getElementById('chatInput').addEventListener('keypress', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });
    
    // Report generation
    document.getElementById('generateReportBtn').addEventListener('click', generateReport);
}

function handleFileSelect(file) {
    state.selectedFile = file;
    document.getElementById('buildKbBtn').disabled = false;
    
    const uploadArea = document.getElementById('uploadArea');
    uploadArea.innerHTML = `
        <div class="upload-icon">✅</div>
        <p><strong>${file.name}</strong></p>
        <p style="color: #888; font-size: 14px; margin-top: 10px;">
            ${(file.size / 1024 / 1024).toFixed(2)} MB
        </p>
    `;
}

async function buildKnowledgeBase() {
    if (!state.selectedFile) return;
    
    const btn = document.getElementById('buildKbBtn');
    const btnText = document.getElementById('buildBtnText');
    
    btn.disabled = true;
    btnText.innerHTML = '<span class="spinner"></span> Building...';
    
    const formData = new FormData();
    formData.append('file', state.selectedFile);
    formData.append('chat_model', document.getElementById('chatModel').value);
    formData.append('embed_model', document.getElementById('embedModel').value);
    
    try {
        const response = await fetch('/api/build-kb', {
            method: 'POST',
            body: formData
        });
        
        const result = await response.json();
        
        if (response.ok) {
            state.kb = result.kb_id;
            state.pdfMeta = result.metadata;
            state.messages = [];
            state.reportCache = {};
            
            updateKBStatus();
            enableChat();
            
            btnText.textContent = 'Rebuild Knowledge Base';
        } else {
            alert('Error: ' + result.error);
            btnText.textContent = 'Build Knowledge Base';
        }
    } catch (error) {
        alert('Error building knowledge base: ' + error.message);
        btnText.textContent = 'Build Knowledge Base';
    } finally {
        btn.disabled = false;
    }
}

function updateKBStatus() {
    const kbStatus = document.getElementById('kbStatus');
    
    if (state.pdfMeta) {
        kbStatus.className = 'kb-status active';
        kbStatus.innerHTML = `
            <h4>✅ Knowledge Base Ready</h4>
            <div class="kb-info">
                <div class="kb-info-item">
                    <strong>PDF Name</strong>
                    <div>${state.pdfMeta.name}</div>
                </div>
                <div class="kb-info-item">
                    <strong>Detected Language</strong>
                    <div>${state.pdfMeta.detectedlang}</div>
                </div>
                <div class="kb-info-item">
                    <strong>Pages Extracted</strong>
                    <div>${state.pdfMeta.pages}</div>
                </div>
                <div class="kb-info-item">
                    <strong>Chunks Indexed</strong>
                    <div>${state.pdfMeta.chunks}</div>
                </div>
            </div>
        `;
    }
}

function enableChat() {
    document.getElementById('chatWarning').classList.add('hidden');
    document.getElementById('chatSection').classList.remove('hidden');
    document.getElementById('reportWarning').classList.add('hidden');
    document.getElementById('reportSection').classList.remove('hidden');
}

async function sendMessage() {
    const input = document.getElementById('chatInput');
    const message = input.value.trim();
    
    if (!message || !state.kb) return;
    
    // Add user message to UI
    addMessageToUI('user', message);
    state.messages.push({ role: 'user', content: message, lang: 'auto' });
    
    input.value = '';
    input.disabled = true;
    document.getElementById('sendBtn').disabled = true;
    
    // Show typing indicator
    const typingId = addTypingIndicator();
    
    try {
        const response = await fetch('/api/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                message: message,
                thread_id: state.threadId,
                kb_id: state.kb,
                outlang: document.getElementById('answerLang').value,
                chat_model: document.getElementById('chatModel').value,
                embed_model: document.getElementById('embedModel').value
            })
        });
        
        const result = await response.json();
        
        removeTypingIndicator(typingId);
        
        if (response.ok) {
            addMessageToUI('assistant', result.answer, result.citations);
            state.messages.push({ 
                role: 'assistant', 
                content: result.answer, 
                lang: result.lang 
            });
        } else {
            alert('Error: ' + result.error);
        }
    } catch (error) {
        removeTypingIndicator(typingId);
        alert('Error sending message: ' + error.message);
    } finally {
        input.disabled = false;
        document.getElementById('sendBtn').disabled = false;
        input.focus();
    }
}

function addMessageToUI(role, content, citations = null) {
    const container = document.getElementById('chatContainer');
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${role}`;
    
    const avatar = role === 'user' ? '👤' : '🤖';
    
    let citationsHTML = '';
    if (citations && citations.length > 0) {
        const citationsList = citations.map(c => 
            `<li>Page ${c.page}, chunk ${c.chunkid} (score: ${c.score.toFixed(3)})</li>`
        ).join('');
        
        citationsHTML = `
            <div class="citations">
                <div class="citations-toggle" onclick="toggleCitations(this)">
                    📎 View ${citations.length} citation(s)
                </div>
                <ul class="citations-list">${citationsList}</ul>
            </div>
        `;
    }
    
    messageDiv.innerHTML = `
        <div class="message-avatar">${avatar}</div>
        <div class="message-content">
            ${content}
            ${citationsHTML}
        </div>
    `;
    
    container.appendChild(messageDiv);
    container.scrollTop = container.scrollHeight;
}

function addTypingIndicator() {
    const container = document.getElementById('chatContainer');
    const typingDiv = document.createElement('div');
    const id = 'typing-' + Date.now();
    typingDiv.id = id;
    typingDiv.className = 'message assistant';
    typingDiv.innerHTML = `
        <div class="message-avatar">🤖</div>
        <div class="message-content">
            <span class="spinner" style="border-color: #ccc; border-top-color: #667eea;"></span>
            Thinking...
        </div>
    `;
    container.appendChild(typingDiv);
    container.scrollTop = container.scrollHeight;
    return id;
}

function removeTypingIndicator(id) {
    const element = document.getElementById(id);
    if (element) element.remove();
}

function toggleCitations(element) {
    const list = element.nextElementSibling;
    list.classList.toggle('show');
    element.textContent = list.classList.contains('show') 
        ? '📎 Hide citations' 
        : `📎 View ${list.children.length} citation(s)`;
}

async function generateReport() {
    const btn = document.getElementById('generateReportBtn');
    const checkboxes = document.querySelectorAll('#reportLanguages input[type="checkbox"]:checked');
    const languages = Array.from(checkboxes).map(cb => cb.value);
    
    if (languages.length === 0) {
        alert('Please select at least one language for the report.');
        return;
    }
    
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner"></span> Generating...';
    
    try {
        const response = await fetch('/api/generate-report', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                messages: state.messages,
                thread_id: state.threadId,
                kb_id: state.kb,
                languages: languages,
                chat_model: document.getElementById('chatModel').value,
                embed_model: document.getElementById('embedModel').value
            })
        });
        
        const result = await response.json();
        
        if (response.ok) {
            state.reportCache = result.reports;
            displayReports(result.reports);
            btn.textContent = 'Regenerate Report';
        } else {
            alert('Error: ' + result.error);
            btn.textContent = 'Generate Report';
        }
    } catch (error) {
        alert('Error generating report: ' + error.message);
        btn.textContent = 'Generate Report';
    } finally {
        btn.disabled = false;
    }
}

function displayReports(reports) {
    const downloadsDiv = document.getElementById('reportDownloads');
    const previewDiv = document.getElementById('reportPreview');
    
    downloadsDiv.innerHTML = '';
    downloadsDiv.classList.remove('hidden');
    
    for (const [lang, content] of Object.entries(reports)) {
        const btn = document.createElement('button');
        btn.className = 'btn btn-secondary';
        btn.textContent = `Download ${lang.toUpperCase()} Report`;
        btn.onclick = () => downloadReport(lang, content);
        downloadsDiv.appendChild(btn);
    }
    
    if (reports.en) {
        previewDiv.classList.remove('hidden');
        previewDiv.innerHTML = `<h4>English Report Preview</h4><hr style="margin: 15px 0;"><pre style="white-space: pre-wrap; font-family: inherit;">${reports.en}</pre>`;
    }
}

function downloadReport(lang, content) {
    const blob = new Blob([content], { type: 'text/markdown' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `report-${lang}.md`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
}
