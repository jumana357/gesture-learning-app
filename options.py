"""Ready-made content for the editor. The teacher picks a card with gestures, nothing is typed.
Change or add lines here to change what the editor offers."""

USERS = {"user1": "User1", "user2": "User2", "user3": "User3", "user4": "User4", "user5": "User5"}
#        photo name in faces/ -> name shown on the screen

# topic -> slides: (title, bullet, bullet, ...)
SLIDES = {
    "Computer Networks": [
        ("Network Layers", "Physical, Data Link, Network, Transport", "Each layer serves the one above it"),
        ("TCP vs UDP", "TCP: reliable and ordered", "UDP: fast, no delivery guarantee"),
        ("IP Addressing", "IPv4 addresses are 32 bits", "IPv6 addresses are 128 bits"),
        ("DNS", "Translates domain names into IP addresses"),
    ],
    "Operating Systems": [
        ("CPU Scheduling", "First come, first served", "Round robin gives each process a time slice"),
        ("Deadlocks", "Processes wait for each other forever", "Prevent by breaking one of four conditions"),
        ("File Systems", "Organize data into files and folders", "Examples: NTFS, ext4"),
    ],
    "Artificial Intelligence": [
        ("Neural Networks", "Layers of connected neurons", "Weights are learned from data"),
        ("Search Algorithms", "Breadth-first and depth-first", "A* uses a heuristic"),
        ("Natural Language", "Understands and produces text", "Used in translation and chatbots"),
    ],
    "Databases": [
        ("Normalization", "Removes repeated data", "Common forms: 1NF, 2NF, 3NF"),
        ("Transactions", "A group of operations that succeed or fail together", "ACID properties"),
        ("Indexes", "Make searches faster", "Cost extra space and slower writes"),
    ],
    "Cybersecurity": [
        ("Encryption", "Symmetric: one shared key", "Asymmetric: public and private keys"),
        ("Passwords", "Store salted hashes, never plain text", "Use two-factor sign-in"),
        ("Phishing", "Fake messages that steal information", "Check the sender and the link"),
    ],
}

# topic -> questions: (question, [four answers], position of the correct one, counting from 0)
QUESTIONS = {
    "Computer Networks": [
        ("Which protocol guarantees delivery?", ["UDP", "TCP", "IP", "ARP"], 1),
        ("How many bits are in an IPv4 address?", ["16", "32", "64", "128"], 1),
        ("What does DNS translate names into?", ["MAC addresses", "Port numbers", "IP addresses", "URLs"], 2),
        ("Which OSI layer does routing?", ["Physical", "Data link", "Network", "Session"], 2),
    ],
    "Operating Systems": [
        ("Which scheduling uses time slices?", ["FIFO", "Round robin", "Shortest job", "Priority"], 1),
        ("A deadlock means processes...", ["Run faster", "Wait forever", "Share the screen", "Exit"], 1),
        ("Which is a file system?", ["NTFS", "HTTP", "BIOS", "SQL"], 0),
    ],
    "Artificial Intelligence": [
        ("What does a neural network learn?", ["Weights", "Cables", "Ports", "Files"], 0),
        ("Which search uses a heuristic?", ["BFS", "DFS", "A*", "Linear"], 2),
        ("A chatbot mainly uses...", ["Text processing", "Routing", "Paging", "Sorting"], 0),
    ],
    "Databases": [
        ("Normalization reduces...", ["Speed", "Repeated data", "Tables", "Keys"], 1),
        ("The A in ACID means...", ["Access", "Atomicity", "Average", "Array"], 1),
        ("An index makes which faster?", ["Writing", "Searching", "Backup", "Login"], 1),
    ],
    "Cybersecurity": [
        ("Asymmetric encryption uses...", ["One key", "Two keys", "No key", "A password"], 1),
        ("Passwords should be stored as...", ["Plain text", "Images", "Salted hashes", "Emails"], 2),
        ("Phishing is a...", ["Fake message", "Firewall", "Cable fault", "Backup"], 0),
    ],
}

TOPICS = list(SLIDES)
