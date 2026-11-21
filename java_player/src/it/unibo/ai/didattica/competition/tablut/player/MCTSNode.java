package it.unibo.ai.didattica.competition.tablut.player;

import it.unibo.ai.didattica.competition.tablut.domain.Action;
import it.unibo.ai.didattica.competition.tablut.domain.State;

import java.util.HashMap;
import java.util.Map;

class MCTSNode {

    final State state;
    final Action actionFromParent;
    final MCTSNode parent;
    double prior;  // P(s,a); root-child priors may receive self-play exploration noise

    final Map<Integer, MCTSNode> children = new HashMap<>();
    int    visitCount = 0;      // N
    double totalValue = 0.0;    // W — accumulated from THIS node's player perspective
    boolean expanded  = false;
    private RepetitionHistory history;

    MCTSNode(State state, Action actionFromParent, MCTSNode parent, double prior) {
        this.state            = state;
        this.actionFromParent = actionFromParent;
        this.parent           = parent;
        this.prior            = prior;
        if (parent == null) this.history = RepetitionHistory.EMPTY;
    }

    void setRootHistory(RepetitionHistory history) {
        if (parent != null) throw new IllegalStateException("Only the root gets the played history");
        this.history = history;
    }

    boolean isRepetitionDraw() {
        // Parents are evaluated before a child can be selected. Don't build histories
        // for all generated children: most may never be visited.
        if (history == null) history = parent.history.afterMove(state);
        return history.isDraw();
    }

    /** Average value from THIS node's current-player perspective. */
    double q() {
        return visitCount == 0 ? 0.0 : totalValue / visitCount;
    }

    /**
     * UCB score as seen by the PARENT node when deciding whether to visit this child.
     * Uses -q() because q() is from this node's player (parent's opponent) perspective;
     * the parent wants to maximise its own value, which equals -child.q().
     */
    double ucbFromParent(double cPuct, int parentVisits) {
        return -q() + cPuct * prior * Math.sqrt(parentVisits) / (1.0 + visitCount);
    }
}
