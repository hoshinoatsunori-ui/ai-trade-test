def order_value(loss_per_trade, stop, round_trip_cost, cap):
    """注文金額（円）= 計画損失 ÷（損切り幅 + 往復コスト）。上限は cap。"""
    return min(loss_per_trade / (stop + round_trip_cost), cap)
