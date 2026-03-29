import React, { useState, useRef, useEffect } from 'react';
import { marked } from 'marked';
import DOMPurify from 'dompurify';

export default function ChatBot({ apiBase }) {
  const [chatOpen, setChatOpen] = useState(false);
  const [message, setMessage] = useState('');
  const [messages, setMessages] = useState([
    { text: "Bonjour ! Je suis l'assistant IA de la DGRE. Je peux analyser les puits actuels, expliquer les indices comme le NDWI ou SAR, ou vous aider à localiser les zones critiques. Que voulez-vous savoir ?", sender: 'bot' }
  ]);
  const [loading, setLoading] = useState(false);
  const messagesEndRef = useRef(null);

  const toggleChat = () => setChatOpen(!chatOpen);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, loading]);

  const sendMessage = async () => {
    if (!message.trim()) return;

    const userMsg = message;
    setMessage('');
    setMessages(prev => [...prev, { text: userMsg, sender: 'user' }]);
    setLoading(true);

    try {
      const response = await fetch(`${apiBase}/api/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: userMsg })
      });
      const data = await response.json();
      setLoading(false);

      // Si le backend renvoie "response" (même en cas de quota/erreur gérée), on l'affiche normalement
      if (data.response) {
        setMessages(prev => [...prev, { text: data.response, sender: 'bot' }]);
      } else if (data.error) {
        setMessages(prev => [...prev, { text: `⚠️ ${data.error}`, sender: 'bot' }]);
      }
    } catch (err) {
      setLoading(false);
      setMessages(prev => [...prev, { text: "⚠️ Impossible de joindre le serveur AquaBot. Vérifiez que `python app.py` est bien lancé.", sender: 'bot' }]);
      console.error(err);
    }
  };

  // Parsing et Sécurisation XSS
  const formatText = (text) => {
    const rawMarkup = marked.parse(text);
    const cleanMarkup = DOMPurify.sanitize(rawMarkup);
    return { __html: cleanMarkup };
  };

  return (
    <>
      <div className={`aquabot-fab ${chatOpen ? 'hidden' : ''}`} id="aquabot-fab" onClick={toggleChat}>
        <span className="fab-icon">🤖</span>
        <span className="fab-tooltip">Posez une question à l'IA</span>
      </div>

      <div className={`aquabot-window ${chatOpen ? 'open' : ''}`} id="aquabot-window">
        <div className="chat-header">
          <div className="chat-title">
            <span className="robot-icon">🤖</span>
            <div>
              <strong>AquaBot Assistant</strong>
              <div className="chat-status">Connecté - Gemini RAG</div>
            </div>
          </div>
          <button className="close-chat" onClick={toggleChat}>✕</button>
        </div>
        
        <div className="chat-messages" id="chat-messages">
          {messages.map((msg, i) => (
            <div key={i} className={`msg-${msg.sender}`} dangerouslySetInnerHTML={formatText(msg.text)} />
          ))}
          {loading && (
            <div className="msg-bot msg-typing" id="loader">
              <span className="dot"></span><span className="dot"></span><span className="dot"></span>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>
        
        <div className="chat-input-area">
          <input 
            type="text" 
            id="chat-input" 
            placeholder="Posez votre question..." 
            value={message}
            onChange={(e) => setMessage(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && sendMessage()}
          />
          <button className="send-btn" onClick={sendMessage}>
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <line x1="22" y1="2" x2="11" y2="13"></line>
              <polygon points="22 2 15 22 11 13 2 9 22 2"></polygon>
            </svg>
          </button>
        </div>
      </div>
    </>
  );
}
