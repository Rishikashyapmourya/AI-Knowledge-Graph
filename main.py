import spacy
import networkx as nx
import matplotlib.pyplot as plt

# Load spaCy model
nlp = spacy.load("en_core_web_sm")


def extract_entities(text):
    """
    Extract named entities from text
    """
    doc = nlp(text)
    entities = []

    for ent in doc.ents:
        entities.append((ent.text, ent.label_))

    return entities


def build_graph(entities):
    """
    Build a directed knowledge graph
    """
    G = nx.DiGraph()

    # Add nodes with labels
    for entity, label in entities:
        G.add_node(entity, label=label)

    # Create relationships (simple sequential logic)
    for i in range(len(entities) - 1):
        G.add_edge(entities[i][0], entities[i + 1][0], relation="connected_to")

    return G


def draw_graph(G):
    """
    Visualize the graph
    """
    pos = nx.spring_layout(G, seed=42)

    plt.figure(figsize=(10, 7))

    # Draw nodes and edges
    nx.draw(G, pos, with_labels=True, node_size=3000, font_size=10)

    # Draw edge labels
    edge_labels = nx.get_edge_attributes(G, 'relation')
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels)

    plt.title("AI Knowledge Graph Builder")
    plt.show()


def main():
    # Read input file
    try:
        with open("data.txt", "r") as file:
            text = file.read()
    except FileNotFoundError:
        print("❌ data.txt file not found!")
        return

    print("\n📄 Input Text:\n", text)

    # Extract entities
    entities = extract_entities(text)

    print("\n🧠 Extracted Entities:")
    for entity in entities:
        print(f"{entity[0]} ({entity[1]})")

    # Build graph
    G = build_graph(entities)

    # Draw graph
    draw_graph(G)


if __name__ == "__main__":
    main()