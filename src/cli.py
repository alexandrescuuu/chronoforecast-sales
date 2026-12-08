from rich.console import Console
from rich.table import Table
from src.forecaster import SalesForecaster, generate_sales_series

console = Console()

def main():
    console.print("[bold cyan]ChronoForecast — Time-Series Retail Demand & Sales Forecaster[/bold cyan]\n")
    series = generate_sales_series(n_days=730)

    forecaster = SalesForecaster()
    metrics = forecaster.fit_and_evaluate(series, test_days=60)

    console.print(
        f"[green]Walk-Forward Backtest (Last {metrics['test_days']} Days)[/green] | "
        f"MAE: [bold]${metrics['mae']}[/bold] | "
        f"RMSE: [bold]${metrics['rmse']}[/bold] | "
        f"Model MAPE: [bold green]{metrics['mape_pct']}%[/bold green] "
        f"(vs. Seasonal Naive: {metrics['seasonal_naive_mape_pct']}%)\n"
    )

    future = forecaster.forecast_horizon(series, horizon_days=14)
    table = Table(title="14-Day Recursive Revenue Forecast")
    table.add_column("Date", style="cyan")
    table.add_column("Day", style="white")
    table.add_column("Promo Campaign", justify="center")
    table.add_column("Predicted Revenue", justify="right", style="bold green")

    for row in future:
        promo_tag = "[yellow]YES[/yellow]" if row["promo_planned"] else "[dim]No[/dim]"
        table.add_row(row["date"], row["weekday"], promo_tag, f"${row['predicted_revenue']:,.2f}")

    console.print(table)

if __name__ == "__main__":
    main()
